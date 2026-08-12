# 大模型基础：Post-Training 算法

> 这篇笔记主要内容来自 Will Brown 的 [On SFT, RL, and on-policy distillation](https://x.com/willccbb/status/2050038277454143918)，和 Nrehiew 的 [SFT, RL, and On-Policy Distillation: A Distributional View](https://nrehiew.github.io/blog/sft_rl_opd/)。

## 目录

- [背景](#背景)
  - [Pretraining](#pretraining)
  - [Mid-Training](#mid-training)
  - [Post-Training](#post-training)
- [Post-Training 算法总览](#post-training-算法总览)
  - [算法分类](#算法分类)
  - [方法对比](#方法对比)
- [数学基础](#数学基础)
  - [Logits 与 Probability](#logits-与-probability)
  - [Cross-Entropy](#cross-entropy)
  - [KL Divergence](#kl-divergence)
- [SFT](#sft)
  - [Training Pipeline](#training-pipeline)
  - [Loss](#loss)
  - [SFT-RS / RFT](#sft-rs--rft)
  - [优势与局限](#优势与局限)
- [RL](#rl)
  - [Policy Gradient](#policy-gradient)
  - [GRPO](#grpo)
  - [Reward Modeling](#reward-modeling)
  - [优势与局限](#优势与局限-1)
- [OPD](#opd)
  - [Training Pipeline](#training-pipeline-1)
  - [Loss](#loss-1)
  - [Teacher Compatibility](#teacher-compatibility)
  - [MOPD](#mopd)
  - [优势与局限](#优势与局限-2)
- [分布、Loss 与梯度](#分布loss-与梯度)
  - [State Visitation Distribution 与 Next-Token Distribution](#state-visitation-distribution-与-next-token-distribution)
  - [SFT、RL 与 OPD 的 Distribution View](#sftrl-与-opd-的-distribution-view)
  - [Cross-Entropy、KL 与 Reward Objective](#cross-entropykl-与-reward-objective)
  - [Forward KL 与 Reverse KL](#forward-kl-与-reverse-kl)
  - [Gradient Geometry](#gradient-geometry)
- [算法选择](#算法选择)
  - [能力缺口与行为缺口](#能力缺口与行为缺口)
  - [SFT、RFT、RL 与 OPD 的选择](#sftrftrl-与-opd-的选择)
  - [训练阶段的切换](#训练阶段的切换)
  - [OPD：Teacher Selection 与 KL Budget](#opdteacher-selection-与-kl-budget)
- [Open-Source Model Training Pipelines](#open-source-model-training-pipelines)
  - [DeepSeek V4](#deepseek-v4)
  - [GLM-5.2](#glm-52)
  - [Kimi K3](#kimi-k3)
  - [MiMo-V2-Flash](#mimo-v2-flash)
  - [Qwen3](#qwen3)
  - [Pipeline Comparison](#pipeline-comparison)
- [训练实践](#训练实践)
  - [Training Metrics](#training-metrics)
  - [Common Failure Modes](#common-failure-modes)
  - [Compute Cost](#compute-cost)
  - [Engineering Considerations](#engineering-considerations)
- [总结](#总结)
- [参考资料](#参考资料)

---

## 背景

语言模型训练通常可以按目标分为 Pretraining、Mid-training 和 Post-Training 三个阶段：

![语言模型训练流程：Pretraining 建立能力底座，Mid-training 定向补强，Post-Training 塑造目标行为，评测结果用于迭代](diagrams/posttrain-training-stages.svg)


### Pretraining

Pretraining 通常在大规模、多来源的文本和代码上进行 next-token prediction。模型从中学习：

- 语言结构和常识；
- 世界知识与领域模式；
- 代码、数学和推理的基础表示；
- 基于上下文预测后续内容的能力。

这一阶段建立模型可表示的知识、模式和通用能力范围。它直接优化 next-token prediction，并不直接优化指令遵循、输出格式或复杂任务中的决策策略。

### Mid-Training
> a.k.a. continued pretraining, domain-adaptive pretraining, long-context training

Mid-training 位于通用预训练和最终行为塑造之间。Mid-training 和 Pre-training 一样，也使用 next-token prediction，但会改变数据配比、数据领域或上下文长度，例如：

- 增加数学、代码、科学或 agent trajectory 数据；
- 继续训练某个专业领域；
- 从普通文本过渡到高质量推理数据；
- 扩展 long-context 能力；
- 在保留大部分原模型权重的前提下，适配词表扩展或稀疏 / 混合 attention 等局部改造。
  > 完整更换 tokenizer 或 attention 架构通常应在 pretraining 前确定，因为它们会改变 token ID、embedding 或模型的信息流。Mid-training 中更常见的是从已有 checkpoint 出发，对词表、上下文长度或 attention 机制做可继承原权重的局部调整，再通过 Mid-Training (a.k.a. continued pretraining) 让模型重新适应。

这一阶段将最终任务所需的知识和基础能力（e.g., 理解目标语言、掌握系统性的领域知识、处理目标上下文长度、读写代码或识别专业符号） 定向补充到模型的能力范围中。
如果模型在清晰提示、示例和多次采样下仍几乎无法表现出基础能力，单靠后续 SFT 或 RL 往往成本很高。此时通常先通过 mid-training 补充基础能力，再训练具体的输出行为。

### Post-Training

进入 Post-Training 时，模型通常已经“有可能”完成目标任务，但还不一定：

- 理解用户期望的回答方式；
- 能稳定调用已有知识和推理能力；
- 符合偏好、安全、格式和工具使用要求。

从训练层级看，Post-Training 是 pretraining / mid-training 之后的一组行为塑造过程，其中可以使用 SFT、蒸馏或 RL 等不同方法：

```text
Post-Training
  ├─ SFT：模仿固定的高质量答案
  ├─ OPD：让外部教师在学生状态上逐 token 纠错
  └─ RL / GRPO：根据结果奖励搜索和强化策略
```

以数学解题为例，SFT 用高质量解题过程建立答案格式和基本步骤；RL 让模型自行生成解法，并依据答案校验结果提高成功解法的概率；OPD 则在 student 生成的推理前缀上，用兼容 teacher 的 next-token distribution 提供逐位置监督。

Pretraining 建立通用能力，mid-training 补充目标领域或上下文所需的能力，post-training 则训练这些能力在具体任务中的调用方式和输出行为。

三者并非严格单向，能力与行为的边界也不是绝对的。SFT 可以顺带教入少量知识，但如果缺少的是大范围专业知识、语言能力或长上下文基础，通常更适合回到 mid-training；如果能力已经存在，只是不能稳定表现出来，则更适合调整 post-training recipe。


## Post-Training 算法总览

### 算法分类

Post-Training 方法可以按两个维度分类：

- **Data collection**：参数更新使用固定数据，还是当前模型新生成的 rollout；
- **Supervision signal**：每个 token 都有训练目标，还是整条回答只获得一个或少数几个结果信号。

![Post-Training 算法在 Data Collection 与 Supervision Signal 两个坐标中的位置](diagrams/posttrain-method-map.svg)

SFT-RS / RFT 的样本即使由当前模型生成，只要筛选后冻结数据再训练，参数更新阶段仍属于 off-policy。`On-policy` 只规定数据由当前模型产生，不规定反馈必须来自 reward 或 teacher；监督粒度与数据来源是两个独立维度。

### 方法对比

下表比较训练轨迹的来源、监督信号、信号密度、优点和限制。

| 方法 | 轨迹来自哪里 | 监督信号 | 信号密度 | 主要优点 | 主要限制 |
|---|---|---|---|---|---|
| SFT | 固定数据 / 教师样本 | 正确 token 的 one-hot 标签 | 稠密 | 简单、稳定、早期收益高 | off-policy；后期边际收益逐渐变小 |
| SFT-RS / RFT | 生成后经过 verifier 过滤的数据 | 幸存样本的 token 标签 | 稠密 | 比无过滤 SFT 的数据质量高 | 仍依赖固定样本，不能自动持续复利 |
| RL / GRPO | 当前学生 rollout | 序列级 reward / advantage | 稀疏 | on-policy；可在 verifier 定义的目标下搜索 | 方差大、起步慢、算力贵 |
| OPD | 当前学生 rollout | 可对齐 teacher 的 next-token distribution | 稠密 | 同时具有 on-policy coverage 和稠密监督 | 要求 token-level 对齐；优化方向由 teacher 约束 |

![不同 post-training 方法的性能—算力概念图](diagrams/posttrain-performance-compute.svg)

图中绿色实线为 SFT、黄色虚线为 SFT-RS / RFT、黑色实线为 OPD，红色实线为 RL。RL 曲线在概念图中前期增长较慢，后期越过教师性能参考线；该走势只用于说明不同方法的典型差异，不代表所有任务的实际 scaling curve。

SFT 通常用于 cold start；RFT 用 verifier 提高固定训练数据的正确率；OPD 迁移已有 teacher policy；RL 通过 reward 搜索和强化新策略。具体选择取决于模型当前能力、可用反馈和训练成本。

## 数学基础

### Logits 与 Probability

语言模型在生成位置 $t$ 输出长度为词表大小的 logits 向量 $z_t$。Softmax 将这些未归一化分数转换为 next-token probability：

$$
\pi_\theta(v\mid s_t)
=
\frac{\exp z_{t,v}}
{\sum_{u\in V}\exp z_{t,u}},
\qquad v\in V
$$

$s_t$ 是当前位置之前的 token 前缀，$\pi_\theta(\cdot\mid s_t)$ 是参数为 $\theta$ 的模型在该前缀上的完整 next-token distribution，$\pi_\theta(v\mid s_t)$ 是其中 token $v$ 的概率。

Softmax 的分母包含该位置的全部 vocabulary logits。因此，即使 loss 最终只读取目标 token 的 probability，该位置的所有 logits 仍共同参与概率计算和反向传播。

### Cross-Entropy

设目标分布为 $Q_t$，模型分布为 $\pi_\theta(\cdot\mid s_t)$。单个位置的 cross-entropy 为：

$$
H\!\left(Q_t,\pi_\theta\right)
=
-\sum_{v\in V}
Q_t(v)\log\pi_\theta(v\mid s_t)
$$

SFT 通常使用 one-hot target。若正确 token 为 $y_t$，只有 $Q_t(y_t)=1$，因此：

$$
H\!\left(Q_t,\pi_\theta\right)
=
-\log\pi_\theta(y_t\mid s_t)
$$

知识蒸馏可以把 teacher 的完整 probability distribution 作为 soft target。One-hot target 只指定一个正确 token；soft target 还保留其他候选 token 的相对概率。

### KL Divergence

KL divergence 衡量两个概率分布的差异：

$$
D_{\mathrm{KL}}(P\|Q)
=
\sum_{v\in V}
P(v)\log\frac{P(v)}{Q(v)}
$$

它与 cross-entropy 的关系为：

$$
D_{\mathrm{KL}}(P\|Q)
=
H(P,Q)-H(P)
$$

当目标分布 $P$ 固定时，$H(P)$ 与模型参数无关，因此最小化 $H(P,Q)$ 和最小化 $D_{\mathrm{KL}}(P\|Q)$ 对模型产生相同梯度。

KL divergence 非负，但通常不对称：

$$
D_{\mathrm{KL}}(P\|Q)
\ne
D_{\mathrm{KL}}(Q\|P)
$$

因此 KL 不是几何意义上的 distance。两个方向对训练梯度的影响将在“Forward KL 与 Reverse KL”一节结合 SFT 和 OPD 说明。

## SFT

SFT 使用固定的“输入—标准回答”数据，把模型带入能够遵循指令、输出正确格式并尝试目标任务的区域。

### Training Pipeline

SFT 使用固定的“问题—标准回答”数据，在标准回答的每个位置提高目标 token 的概率。

![SFT：input IDs 经过模型产生逐位置 vocabulary logits，再与 shifted labels 计算 token-level cross-entropy](diagrams/posttrain-sft-flow.svg)

### Loss

用公式表示，设训练数据为 $(x,y)$，其中 $y=(y_1,\ldots,y_T)$。标准 SFT 最小化交叉熵：

$$
\mathcal{L}_{\text{SFT}}(\theta)
=
-\mathbb{E}_{(x,y)\sim\mathcal{D}}
\left[
\sum_{t=1}^{T}
\log \pi_\theta(y_t\mid x,y_{<t})
\right]
$$

把 $\pi_\theta$ 展开到 logits 层，可以直接观察 cross entropy 的计算过程。模型在位置 $t$ 输出覆盖整个词表的 logits：

$$
z_t\in\mathbb{R}^{|V|},
\qquad
p_{t,v}
=
\operatorname{softmax}(z_t)_v
=
\frac{e^{z_{t,v}}}
{\sum_{u\in V}e^{z_{t,u}}}
$$

该位置的 label 是 $y_t$ 时，token loss 为：

$$
\ell_t
=
-\log p_{t,y_t}
=
-z_{t,y_t}
+
\log\sum_{u\in V}e^{z_{t,u}}
$$

因此，从**前向 loss 的数值**看，公式最终读取的是 label token 对应的 probability。但这不意味着只有一个 logit 参与计算：$p_{t,y_t}$ 的 softmax 分母包含该位置的全部 vocabulary logits。对应的梯度是：

$$
\frac{\partial\ell_t}{\partial z_{t,v}}
=
p_{t,v}
-
\mathbf{1}[v=y_t]
$$

梯度下降会提高 label token 的 logit，并按照当前 probability 降低其他 token 的 logits：

> **每个位置只有 label token 被当作正目标，但该位置的整列 vocabulary logits 都参与 softmax、loss 和反向传播。**

实际 SFT 通常会 mask 掉 prompt 对应的位置，只对 completion 的 shifted labels 求和或取平均；上面的 $\sum_{t=1}^{T}$ 可以理解为遍历所有未被 mask 的 completion token。

如果 $y$ 来自一个更强教师，SFT 就是在模仿教师采样出来的完成；如果来自人工数据，可以把人类视作数据教师。

### SFT-RS / RFT

Rejection-Sampled Fine-Tuning 的典型流程是：

```text
对每个 prompt 采样多个回答
  → 用规则、单元测试、judge 或 reward model 评分
  → 丢掉失败样本
  → 对通过验证的样本做 SFT
```

![SFT-RS / Rejection FT：生成、验证、冻结数据，再做 SFT](diagrams/posttrain-rft-flow.svg)

其损失仍然是交叉熵，只是数据集变成：

$$
\mathcal{D}_{\text{RS}}
=
\{(x,y)\mid y\sim\pi_{\text{sample}},\;V(x,y)=1\}
$$

它通常比“不加筛选地模仿所有样本”更好，因为显式提高了训练数据的正确率。

如果先生成一批数据、固定下来，再训练很多步，参数更新阶段仍属于 off-policy learning。Verifier 改变了进入训练集的样本，但没有消除训练 states 与推理 states 之间的差异。

### 优势与局限

SFT 在 post-training 早期特别有效：教师样本包含大量学生尚未掌握的信息；每个 completion token 都有梯度；训练不需要在线 rollout、verifier 或高方差策略梯度。

它的主要局限来自 fixed data。Student 逐渐接近数据分布后，新增 epoch 更多是在重复已有模式，边际信息量下降。Teacher forcing 只训练 reference prefixes，也会产生 exposure bias。

[Will Brown 的《On SFT, RL, and on-policy distillation》](https://x.com/willccbb/status/2050038277454143918)把 SFT 的“上限”粗略描述为教师水平。模型容量、数据覆盖、优化和泛化共同决定实际结果；student 可能在个别评测上超过 teacher samples 的平均表现，但 fixed data 不会自动把 student 新生成的行为加入下一轮训练数据。

## RL

RL 让当前模型先生成回答，再根据结果反馈改变这些回答的概率。它不要求每个位置都有标准 token，而是优化由 verifier 或 reward model 定义的目标。

### Policy Gradient

SFT 提供可逐 token 模仿的标准答案，RL 则只提供本次生成结果的得分。模型先自行生成答案，再从结果中反推值得增加概率的行为。

用公式表示，以 outcome-reward RL 为例，学生先生成自己的回答：

$$
\hat y\sim\pi_\theta(\cdot\mid x)
$$

再从 verifier 得到 $R(x,\hat y)$，用 baseline 或组内均值构造 advantage：

$$
A(\hat y)=R(x,\hat y)-b(x)
$$

策略梯度的基本形式为：

$$
\nabla_\theta J(\theta)
=
\mathbb{E}
\left[
\sum_t
A_t
\;\nabla_\theta\log\pi_\theta(\hat y_t\mid x,\hat y_{<t})
\right]
$$

这个式子描述的是一次“按结果调整采样概率”的更新：

- $\nabla_\theta\log\pi_\theta(\hat y_t\mid x,\hat y_{<t})$ 给出一个方向：参数怎样变化，才能提高当前上下文中已采样 token $\hat y_t$ 的概率。
- $A_t$ 是这个方向的带符号权重。$A_t>0$ 时提高该 token 的概率，$A_t<0$ 时降低，绝对值越大，更新越强。
- $\sum_t$ 把一条回答中所有 token 的更新相加，$\mathbb{E}$ 再对不同 prompt 和 rollout 取平均，减少单次采样带来的噪声。

因此，如果把梯度写成参数更新，直观形式就是：

$$
\theta
\leftarrow
\theta
+
\eta
\sum_t
A_t\nabla_\theta\log\pi_\theta(\hat y_t\mid x,\hat y_{<t})
$$

这里写的是最大化期望奖励的 **gradient ascent**；代码中若把目标写成 loss，通常会在前面加负号再做 gradient descent。

### GRPO

下图用同一 prompt 的三条 rollout 举例。三条回答的平均奖励为 $0.53$：奖励高于平均值的回答得到正 advantage，其中已采样 token 的概率被提高；低于平均值的回答得到负 advantage，其中已采样 token 的概率被降低。

![策略梯度：同一 prompt 的多条 rollout 通过组内 baseline 得到 advantage，并据此提高或降低已采样 token 的概率](diagrams/posttrain-policy-gradient-intuition.svg)

GRPO 会进一步对组内奖励做标准化；在 outcome supervision 下，同一条回答的 advantage 通常分配给该回答的所有 token。这种做法能把“整条回答比平均水平好还是差”传回模型，却不能精确判断是哪一个 token 导致最终成败，这就是序列级奖励的 credit assignment 问题。

RL 每轮都用更新后的模型重新采样：

```text
当前学生采样
  → verifier 选出相对更好的行为
  → 更新学生
  → 改进后的学生生成下一批数据
  → 再更新
```

![RL / GRPO：student rollout、sequence reward、advantage 与 on-policy update](diagrams/posttrain-rl-flow.svg)

训练分布随模型更新而变化，因此新采样到的成功解法可以进入后续 rollout 并继续得到强化。

### Reward Modeling

RL 的监督来源可以是确定性 verifier，也可以是学习得到的 reward model：

- 数学答案、代码单元测试和工具执行结果适合 rule-based verifier；
- 偏好、写作质量和开放式问答通常需要 pairwise preference model 或 LLM judge；
- outcome reward 只判断最终结果，process reward 还会评价中间步骤。

Reward 并不等于真实目标。训练前需要验证它与人工评测的一致性、对长度和格式的偏差，以及模型能否利用漏洞获得高分。若 reward 可被 hack，RL 会稳定地优化错误目标。

### 优势与局限

RL 的优势是 on-policy 闭环：当前策略的偶然成功会被强化，并进入下一轮 sampling distribution。只要 verifier 能可靠识别更优结果，RL 就有机会发现固定教师数据中没有出现的策略。

它的代价是 rollout、reward evaluation 和训练 forward/backward 都需要算力。Sequence-level reward 还存在 credit assignment 问题；模型初始成功率过低、组内 reward 几乎无方差时，policy gradient 很难获得有效方向。

## OPD

[On-Policy Distillation（OPD）](https://thinkingmachines.ai/blog/on-policy-distillation/) 使用当前学生生成的 rollout，并让教师在这些学生实际访问到的前缀上提供逐 token 反馈。它同时具有 on-policy 数据覆盖和蒸馏的稠密监督：

- 训练轨迹随当前学生更新，能覆盖学生自己的错误前缀；
- 每个 rollout token 都能获得教师分布，而不只在序列终点获得 reward。

RL 主要用结果奖励评价整条 rollout；OPD 则沿着同一条 rollout 比较师生的 next-token 分布。

### Training Pipeline

```text
从训练集采样一个 prompt
  → 当前 student 以 no-grad 方式生成 rollout
  → 拼接 input_ids = prompt + rollout
  → student（with grad）和 fixed teacher（no grad）分别做一次 causal forward
  → 对 rollout 中的每个 token，读取它前一个位置输出的 student / teacher logits
  → 比较两组 next-token 分布，计算 reverse KL 或 log-ratio
  → 反向传播，只更新 student
  → 用更新后的 student 生成下一批 rollout
```

![OPD：student 先生成 rollout，再将 prompt 与完整 rollout 分别一次输入 student 和 teacher，比较对应位置的 vocabulary logits 并产生 reverse-KL token signal](diagrams/posttrain-opd-flow.svg)

> Student 在 rollout 采样时已经产生过 next-token logits，但生成通常在 no-grad 模式或独立推理引擎中进行，不会保留训练所需的计算图；模型参数也可能在采样与更新之间发生变化。因此训练阶段通常会再做一次带梯度的 student forward。Teacher 只负责评分，可以在 no-grad 模式下对整条序列做一次 forward。

用 $x$ 表示 prompt，$\hat y=(\hat y_1,\ldots,\hat y_T)$ 表示 student rollout。OPD 在每个生成前缀 $s_t=(x,\hat y_{<t})$ 上比较师生的 next-token 分布。这里的 $s_t$ 是生成第 $t$ 个 rollout token 之前已经出现的 token 前缀。

对 rollout 中的每个 token $\hat y_t$，student 和 teacher 分别给出“在前缀 $s_t$ 后下一个 token 是什么”的 vocabulary logits。例如 prompt 为 `[x₁, x₂]`、rollout 为 `[a₁, a₂, a₃]` 时，完整输入是 `[x₁, x₂, a₁, a₂, a₃]`；训练依次比较 `x₂` 位置输出的 logits（预测 `a₁`）、`a₁` 位置输出的 logits（预测 `a₂`）和 `a₂` 位置输出的 logits（预测 `a₃`）。

### Loss

在生成第 $t$ 个 rollout token 之前，student 和 teacher 都看到同一个前缀 $s_t=(x,\hat y_{<t})$，并分别输出下一个 token 在整个词表上的概率分布：

$$
p_{\theta,t}(v)=\pi_\theta(v\mid s_t),
\qquad
p_{T,t}(v)=\pi_T(v\mid s_t)
$$

Loss 比较的是这两组 next-token 概率。OPD 常用 reverse KL，计算时可以比较整个词表上的两组概率，也可以只使用本轮实际采样 token 的 log-prob。下面的三 token 例子分别给出两种计算方式。

> OPD 算法的 Loss 计算并不限定必须使用 reverse KL；实际方法也可以采用 forward KL、JSD 或其他逐 token 蒸馏目标。

#### 单个位置的计算

假设在某个前缀 $s_t$ 后，词表只有 `A`、`B`、`C` 三个候选 token：

| 候选 token | `A` | `B` | `C` |
|---|---:|---:|---:|
| Student $p_{\theta,t}$ | 0.50 | 0.20 | 0.30 |
| Teacher $p_{T,t}$ | 0.20 | 0.50 | 0.30 |

Student 更偏向 `A`，teacher 更偏向 `B`。OPD 的训练信号需要让 student 看到这种分歧。

#### Full-Vocabulary Reverse KL

Full-vocabulary KL 在每个 rollout 位置比较完整的两组词表概率：

$$
\mathcal L_{\mathrm{full},t}
=
D_{\mathrm{KL}}
\left(
p_{\theta,t}\|p_{T,t}
\right)
=
\sum_{v\in V}
p_{\theta,t}(v)
\log
\frac{p_{\theta,t}(v)}{p_{T,t}(v)}
$$

在上面的三 token 例子中：

$$
\mathcal L_{\mathrm{full},t}
=
0.50\log\frac{0.50}{0.20}
+
0.20\log\frac{0.20}{0.50}
+
0.30\log\frac{0.30}{0.30}
\approx 0.275
$$

这个标量同时包含 `A`、`B`、`C` 上的师生差异。最小化它时，梯度会经过 student 在该位置输出的全部 vocabulary logits，使 student 的 next-token 分布向 teacher 靠近；teacher logits 只提供目标，不参与反向传播。


#### Sampled-Token Log-Ratio

Full-vocabulary KL 需要取得 teacher 在整个词表上的概率。另一种做法只取得本轮 rollout 实际采样 token $\hat y_t$ 的 student / teacher log-prob。

Reverse KL 可以写成：

$$
D_{\mathrm{KL}}(p_{\theta,t}\|p_{T,t})
=
\mathbb E_{v\sim p_{\theta,t}}
\left[
\log p_{\theta,t}(v)-\log p_{T,t}(v)
\right]
$$

由于 $\hat y_t$ 正是从当前 student 分布 $p_{\theta,t}$ 中采样得到的，

$$
\log p_{\theta,t}(\hat y_t)
-
\log p_{T,t}(\hat y_t)
$$

就是这个期望中的一个 Monte Carlo 样本。它只代表本次抽中的 token，因此单个值可以为负；KL 的非负性针对所有可能 token 的期望，而不是每个样本。

为了直接表示这个 token 应该被上调还是下调，将上式取反并定义为 **teacher advantage**：

$$
A_t^{\mathrm{teach}}
=
\log p_{T,t}(\hat y_t)
-
\log p_{\theta,t}(\hat y_t)
$$

$A_t^{\mathrm{teach}}$ 为正值时表示 teacher 比 student 更支持该 token，负值表示 teacher 更不支持该 token。

例如上表中 student 实际采样了 `B`，则：

$$
A_t^{\mathrm{teach}}
=
\log\frac{0.50}{0.20}
\approx 0.916
$$

这是正信号，更新会提高 student 在前缀 $s_t$ 后生成 `B` 的概率。如果本轮采样的是 `A`，则

$$
A_t^{\mathrm{teach}}
=
\log\frac{0.20}{0.50}
\approx -0.916
$$

这是负信号，更新会降低 student 在该前缀后生成 `A` 的概率。

#### Sampled-Token Update

Sampled-token update 可以拆成三步：读取实际采样 token 的两个 log-prob，计算 $A_t^{\mathrm{teach}}$，再把它作为固定权重乘到 student log-prob 上：

$$
\mathcal L_{\mathrm{sample}}
=
-\frac{1}{N}
\sum_t
\operatorname{sg}\!\left(A_t^{\mathrm{teach}}\right)
\log p_{\theta,t}(\hat y_t)
$$

$\operatorname{sg}$ 表示 stop-gradient。计算 $A_t^{\mathrm{teach}}$ 时虽然使用了 student log-prob，但反向传播把整个权重视为常数；梯度只经过公式末尾的 student log-prob。

最小化该 Loss 时：

- $A_t^{\mathrm{teach}}>0$：提高实际采样 token 的 student log-prob；
- $A_t^{\mathrm{teach}}<0$：降低实际采样 token 的 student log-prob；
- teacher 始终 no-grad，只有公式末尾的 student log-prob 向 student 参数传递梯度。

该式使用 score-function estimator 估计 full reverse-KL 的梯度。Stop-gradient 把 log-ratio 作为采样 token 的固定更新权重，避免沿权重内部的 student log-prob 再次求导。

#### 两种方式的取舍

| 计算方式 | 一次在一个位置比较什么 | 主要特点 |
|---|---|---|
| Full-vocabulary KL | 词表中所有候选 token 的两组概率 | 信号完整、方差较小；需要保存或传输完整 teacher 分布 |
| Sampled-token log-ratio | 本轮实际采样 token 的两个 log-prob | 数据传输和 Loss 计算更轻；单样本方差更大，需要更多位置和 rollout 求平均 |

两种方式的 student / teacher forward 通常都会在模型内部产生 vocabulary logits。Sampled-token 方式节省的主要是完整 teacher logits 的保存与跨设备传输；如果 teacher 由推理服务提供，服务只返回实际采样 token 的 log-prob 即可。

### Teacher Compatibility

逐 token OPD 要求 teacher 与 student 能在相同位置比较 next-token distribution。最理想的是同一模型家族中的不同规模或不同训练阶段：它们通常共享 tokenizer、词表和相近的训练 recipe，此时 logit 差异更可能反映能力差距。

跨模型家族蒸馏需要额外处理两类不兼容：

1. **Tokenizer mismatch**：相同字符串的 token boundaries 不同，无法直接比较同一位置、同一词表上的完整分布；
2. **Recipe mismatch**：teacher 的格式、语气、推理长度和结构习惯也会进入监督信号，但这些差异不一定是需要迁移的能力。

跨 tokenizer 蒸馏仍可采用字符级、序列级或显式对齐目标，但它们已经不是朴素的逐 token OPD，成本和实现复杂度也明显更高。

### MOPD

Multi-Teacher On-Policy Distillation（MOPD）把多个 domain teachers 的能力合并到一个 student。Student 仍生成统一的 on-policy rollout，训练系统根据 prompt 的 domain、reasoning-effort 或 task metadata 选择对应 teacher：

$$
\mathcal L_{\mathrm{MOPD}}
=
\mathbb E_{(x,d),\,\hat y\sim\pi_\theta}
\left[
\sum_t
w_d\,
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid s_t)
\;\|\;
\pi_{T_d}(\cdot\mid s_t)
\right)
\right]
$$

其中 $d$ 表示领域或训练配置，$w_d$ 控制不同 teacher 的权重。MOPD 不做 checkpoint weight averaging，而是在 student 访问的 states 上学习各 specialist 的 token-level preferences。DeepSeek V4、MiMo-V2-Flash、GLM-5.2 和 Kimi K3 的公开材料均描述了这类 consolidation；各模型采用的 teacher routing、KL 形式和 clipping 设置不同。

### 优势与局限

#### 相对 SFT 的优势

SFT 主要在固定答案的 reference prefixes 上训练；OPD 则在当前 student rollout 的前缀上读取 teacher 分布，因此可以直接训练 student 实际生成的错误前缀。两者对应不同的 state visitation distributions。

此外，教师不需要自回归生成完整答案，只需对学生已经生成的 token 做 log-prob 计算，工程上更接近并行 prefill，通常比教师采样便宜。

#### 前提和能力边界

OPD 的主要条件：

- 教师和学生共享可比较的 token 空间；
- 教师在学生前缀上仍能给出有意义、校准较好的分布；
- student 与 teacher 的 next-token distributions 不能相距过远；
- rollout、教师 log-prob 和更新版本必须正确对齐。

Thinking Machines 的 [On-Policy Distillation：Distillation for reasoning](https://thinkingmachines.ai/blog/on-policy-distillation/#on-policy-distillation) 使用 Qwen3-8B-Base 作为学生，从 AIME’24 得分 60% 的 SFT-400K checkpoint 开始训练。OPD 约用 150 steps（约 77K prompts，每个 prompt 采样 4 条回答）达到 70%；对照组 SFT-2M 的 70% 则来自对 SFT scaling curve 的外推。报告按 FLOPs 估算两种方法达到相近分数的成本，并对 **9×** 和 **30×** 给出不同的核算边界。Thinking Machines 实验报告中的两句原文为：

> “baseline cost reduction of 9x”
>
> “total cost reduction is about 30x”

其中 9× 假设已有 teacher-generated SFT 数据集，或生成数据的成本可以由多次训练摊销；30× 则把 teacher 为 off-policy SFT 生成数据的计算也计入基线。因此 **9–30× 是这组 AIME’24 实验相对于外推 SFT-2M 基线的估算区间**，不是所有任务或所有实现都能复现的固定倍率。

OPD 仍然以教师分布为优化方向，因此不能像 verifier-driven RL 那样独立发现教师明确不偏好的策略。不过，“教师约束优化方向”不等于“学生的 benchmark 分数存在严格的 teacher ceiling”。

Student 的某个评测分数仍可能超过 teacher 的直接解码结果，原因包括：

- 训练专门覆盖了学生自己的错误 states，而教师的 greedy / sampled answer 并没有针对这些错误；
- full-vocabulary KL 学习 teacher distribution，sampled-token loss 则对其更新方向进行采样估计，而不是复制 teacher 的一次解码结果；
- 学生的容量、初始化、entropy 和 decoding 与教师不同；
- 多教师 OPD 可以组合不同 specialist 的局部优势。

## 分布、Loss 与梯度

Post-Training 的一次更新包含三个要素：

1. 进入训练的前缀；
2. 这些前缀上 next-token probability 的更新方向；
3. Loss 对参数求导后，有限 batch 中梯度的方差和稳定性。

这三个问题分别对应 state visitation distribution、训练目标和 gradient geometry。

### State Visitation Distribution 与 Next-Token Distribution

在生成第 $t$ 个 token 前，模型已经看到的内容记为：

$$
s_t=(x,y_{<t})
$$

这里涉及两种不同的分布。强化学习和模仿学习论文通常用 **state visitation distribution** 描述一个 policy（即用来生成 token 的模型）会访问哪些 states；语言模型论文通常用 **next-token distribution** 描述模型在给定前缀后对下一个 token 的预测：

- **State visitation distribution** $d_\pi(s)$：policy $\pi$ 在训练过程中会访问哪些 prompt 和生成前缀。在语言模型中，一个 state 就是 prompt 与已经生成的前缀；
- **Next-token distribution** $\pi_\theta(\cdot\mid s)$：给定前缀 $s$ 后，模型如何给词表中的候选 token 分配概率。

| 方法 | State visitation distribution 的来源 | 每个 state 上如何更新 next-token distribution |
|---|---|---|
| SFT | 固定数据中的 reference prefixes | 提高 reference next token 的概率 |
| SFT-RS / RFT | 筛选后冻结的成功轨迹 | 提高成功轨迹中 next token 的概率 |
| RL | 当前模型的 rollout prefixes | 根据 reward / advantage，提高或降低已采样 token 的概率 |
| OPD | 当前模型的 rollout prefixes | 使 student 分布靠近 teacher 的 next-token distribution |

Fixed-data training 和 on-policy training 的区别在 state visitation distribution。假设固定答案包含前缀 `A → B`，而模型推理时生成了 `A → B'`，SFT 数据未必包含如何从 `A → B'` 继续。这种由 teacher forcing 引起的 train–test distribution mismatch 通常称为 **exposure bias**。

On-policy 方法在模型更新后重新生成 rollout，因此能够在当前模型实际访问的 states 上训练。On-policy 只规定 state 的来源，不规定监督来自 reward 还是 teacher，也不保证反馈无偏或训练稳定。

### SFT、RL 与 OPD 的 Distribution View

[Nrehiew 的《SFT, RL, and On-Policy Distillation Through a Distributional Lens》](https://nrehiew.github.io/blog/sft_rl_opd/)从 state 来源和概率质量的移动方向比较 SFT、RL 与 OPD。

![分布视角下的 SFT、RL 与 OPD：SFT 追逐固定外部数据分布，RL 在当前策略附近把概率质量移向高奖励 rollout，OPD 在 student 访问到的 states 上接受 teacher 的逐 token 定向](diagrams/posttrain-distributional-view.svg)

| 方法 | 在哪些 states 上更新 | 概率质量向哪里移动 |
|---|---|---|
| SFT | 固定 reference prefixes | 数据中的目标 token |
| RL | 当前模型的 rollout prefixes | 获得更高 reward 的已采样行为 |
| OPD | 当前模型的 rollout prefixes | Teacher 在相同前缀上更支持的 token |

**SFT** 的目标由固定数据定义。它能直接提高模型原本很少生成的行为，但也会学习数据中的格式、措辞和偏差。数据分布过窄或与当前模型差异过大时，持续训练可能覆盖原有行为。

**RL** 不要求预先给出完整的正确答案分布。它从当前模型能够采样到的行为开始，通过 reward 提高相对更好行为的概率。探索范围、学习率和显式 KL constraint 共同决定每轮分布移动的幅度。

**OPD** 的 states 来自当前模型，方向来自 teacher。它可以纠正当前模型自己的错误前缀，但不会自动发现 teacher 明确不支持的策略。

Nrehiew 的小规模代码编辑实验展示了 state visitation distribution 的影响：

| OPD teacher | Teacher Pass@1 / LVB | OPD student Pass@1 / LVB |
|---|---:|---:|
| SFT teacher | 0.775 / 0.286 | 0.800 / 0.297 |
| RL teacher | 0.792 / 0.320 | 0.787 / 0.314 |

两个 OPD students 都保留了更多初始模型的局部行为，最终指标也没有简单复制 teacher 的排序。Teacher 决定局部更新方向，student rollout 决定哪些 states 被反复训练。该结果来自特定的代码编辑实验，不代表一般性能排序。实验中的 OPD entropy 比 RL 下降更快，表明稠密 teacher signal 在这一设置下更快地压缩了 next-token distribution。

### Cross-Entropy、KL 与 Reward Objective

Post-Training 需要分别说明训练前缀的来源，以及模型在每个前缀上的优化目标。整体 Loss 可以写成：

$$
\mathcal L(\theta)
=
\mathbb E_{s\sim d_{\mathrm{train}}}
\left[
\ell(\theta;s)
\right]
$$

其中，训练使用的 state visitation distribution $d_{\mathrm{train}}(s)$ 决定哪些前缀进入训练，以及每种前缀出现的频率；局部目标 $\ell(\theta;s)$ 决定如何更新该前缀上的 next-token distribution。Cross-entropy、KL 和 reward objective 都是局部目标的具体形式。在 on-policy 训练中，$d_{\mathrm{train}}=d_{\pi_\theta}$，它会随模型更新而变化。

KL 用来衡量同一个 state 上两组 next-token distributions 的差异。例如，固定数据蒸馏和 OPD 都可以使用 token-level KL，但前者在固定数据提供的前缀上计算 KL，后者在当前模型 rollout 产生的前缀上计算 KL。相反，同样使用当前模型产生的前缀，RL 可以依据 reward / advantage 更新，OPD 则可以依据 teacher KL 更新。

| 方法 | 主要 objective | 目标的形式 |
|---|---|---|
| SFT | Cross-entropy | 数据 token 形成的 one-hot distribution |
| Off-policy KD | Cross-entropy 或 KL | 固定 states 上的 teacher distribution |
| OPD | Token-level KL 或 sampled log-ratio | On-policy states 上的 teacher distribution |
| RL | Expected reward | Verifier 或 reward model 对 rollout 的评分 |

SFT 的 one-hot cross-entropy 等价于最小化目标分布到模型分布的 forward KL，差别只是一个与模型参数无关的 entropy 常数。Knowledge distillation 和 OPD 显式比较两组 next-token distributions，但 KL 的方向和具体 estimator 由实现决定。

RL 则不先构造完整的 target next-token distribution。Policy gradient 根据 reward 调整已采样行为的概率；RL recipe 中的 KL 通常用于限制模型偏离 reference policy，而不是把 reference policy 当作主要学习目标。因此不能把 RL 简化为“使用 reverse KL”。

### Forward KL 与 Reverse KL

下图把固定目标记为 $P_T$，把需要更新的模型分布记为 $P_S$。Forward 和 reverse 只描述 KL 两个参数的顺序，与训练流程的先后无关。

![KL divergence 的定义，以及 forward KL 与 reverse KL 在 student 表达能力受限时分别呈现的 mode-covering 和 mode-seeking 更新](diagrams/posttrain-kl-forward-reverse.svg)

Forward KL 为：

$$
\mathcal L_{\mathrm{forward}}
=
D_{\mathrm{KL}}(P_T\|P_S)
$$

它对 student logit $z_v$ 的梯度为：

$$
\frac{\partial\mathcal L_{\mathrm{forward}}}{\partial z_v}
=
P_S(v)-P_T(v)
$$

Student 给 token $v$ 的概率高于 target 时，梯度下降会降低它的 logit；低于 target 时则会提高。Teacher 支持的各个 modes 都进入目标，因此在 student 表达能力受限时，forward KL 通常表现出 mode-covering 倾向。

Reverse KL 为：

$$
\mathcal L_{\mathrm{reverse}}
=
D_{\mathrm{KL}}(P_S\|P_T)
$$

其 student-logit 梯度为：

$$
\frac{\partial\mathcal L_{\mathrm{reverse}}}{\partial z_v}
=
P_S(v)
\left[
\log\frac{P_S(v)}{P_T(v)}
-
D_{\mathrm{KL}}(P_S\|P_T)
\right]
$$

这个梯度由 student 自己的概率加权。Student 已经分配较多概率、但 teacher 不支持的 token 会受到较强抑制；student 几乎不产生的 token 获得的直接信号较弱。在多峰目标和表达能力受限的条件下，reverse KL 通常表现出 mode-seeking 倾向。

如果 student 可以精确表示 target，并优化到全局最优，两种 KL 的最优解都是 $P_S=P_T$。KL 方向影响的是训练过程对不同分歧项的加权方式。OPD 可以采用任一方向；前文的 sampled-token log-ratio 是 reverse-KL 梯度的一种采样估计。

### Gradient Geometry

Cross-Entropy、KL 和 expected-reward objective 定义优化目标的数学形式，并决定 next-token distribution 的更新方向。对目标函数求导后，分布层面的目标转化为模型参数的梯度。Gradient geometry 描述有限 batch 中各样本和 token 的梯度大小、方向、集中程度及相互抵消情况。

比较不同算法时，需要区分三个层次：

- **反馈粒度**：Loss 使用逐 token 反馈，还是整条 rollout 的 reward。序列级 reward 通常还需要通过 advantage 或 credit assignment 转换为各生成位置上的更新权重。
- **分布更新方向**：Cross-Entropy 使模型靠近数据标签，KL 使 student 靠近 teacher，expected-reward objective 则提高高 reward 行为的概率。
- **Gradient geometry**：在有限 batch 中，各个样本和 token 产生的梯度大小与方向如何分布。这些梯度可能彼此一致、相互抵消，也可能集中在少数样本或位置，从而影响训练方差、稳定性和效率。

![不同 Post-Training 算法的梯度形态：RL 的噪声分量在 batch 内相消，SFT 与同族 OPD 产生稠密且有方向的更新，距离过远的 OPD teacher 可能产生重尾贡献](diagrams/posttrain-gradient-shapes.svg)

| 方法 | 反馈粒度 | 分布更新方向 | 主要梯度问题 |
|---|---|---|---|
| SFT | 每个目标 token | 数据分布 | 数据偏差会在许多 token 上持续累积 |
| RL | 通常每条 rollout 一个 outcome reward | 高 reward 行为 | Credit assignment 困难，方差较高 |
| 同族 OPD | 每个 rollout token 的 teacher signal | Teacher distribution | Teacher bias 会直接进入梯度 |
| 远距离 teacher 的 OPD | 同上 | Teacher distribution | 少数高分歧 position–token 项可能主导更新 |

Outcome-RL 通常把同一个 sequence advantage 乘到一条 rollout 的多个 token 上，但多数 token 未必是结果变化的直接原因。不同样本中的无关梯度分量会在 batch 内相互抵消，稳定相关的 reward signal 才能保留下来。Will Brown 将这种现象称为 [destructive interference](https://x.com/willccbb/status/2050038277454143918)。GRPO 的 group-relative baseline 还会降低 reward 差异很小的 prompt group 的贡献。

SFT 的梯度在每个目标位置都指向数据 token，方差通常较低，但这也意味着数据中的系统性偏差会持续叠加。

OPD 同样提供稠密信号。Teacher 与 student 较接近时，贡献通常分布在许多位置；两者距离过远时，少数 teacher / student 概率差异极大的 position–token 项可能导致 loss spike 或过大的参数更新。训练时应同时监控平均 KL、KL 高分位数、log-ratio tails、clipping fraction 和 gradient norm。

## 算法选择

### 能力缺口与行为缺口

单次回答失败不足以判断模型是否缺少相关能力。可以使用 demonstration、hint、工具和多次采样进行探测：

| 探测结果 | 主要问题 | 训练方向 |
|---|---|---|
| 在额外帮助下仍几乎无法完成任务 | 相关知识或基础表示不足 | 通过 pretraining / mid-training 补充能力 |
| 在额外帮助下能够完成，但普通回答不稳定 | 能力部分存在，调用方式不稳定 | 使用 Post-Training 调整行为 |

两类问题没有严格边界。这里的判断用于确定主要瓶颈，而不是给训练阶段划出互不重叠的定义。

### SFT、RFT、RL 与 OPD 的选择

进入 Post-Training 后，先判断目标行为是否已经出现在当前模型或可用 teacher 的分布中：

| 条件 | 优先方法 | 原因 |
|---|---|---|
| 目标格式、关键步骤或工具调用几乎从不出现 | SFT | 用固定示范建立初始行为 |
| 当前模型偶尔成功，且 verifier 可靠 | SFT-RS / RFT | 过滤成功轨迹后进行低方差训练 |
| 当前模型能够生成相关状态，并有兼容 teacher | OPD | 在当前 states 上获得稠密 teacher signal |
| 当前模型偶尔成功，且结果可可靠评分 | RL | 通过试错搜索和强化高 reward 策略 |
| Teacher 不能逐 token 对齐 | SFT / RFT | 使用 teacher 生成或筛选的完整序列 |

SFT、RFT 和 OPD 主要迁移已有的数据或 teacher behavior；RL 可以在 verifier 的约束下强化训练前没有固定示范的新策略。RL 需要 rollout 之间存在可识别的 reward 差异；OPD 则要求 teacher 在 student states 上给出有意义且与 student 支持集有一定重叠的 next-token distribution。

### 训练阶段的切换

常见起点是先用低方差方法建立可用行为，再增加 on-policy training：

```text
（必要时）Mid-training 补充基础能力
  → SFT 建立初始行为
  → （可选）RFT / OPD 迁移已有策略
  → RL 搜索和强化高 reward 策略
  → （可选）MOPD 整合多个 specialists
```

这不是固定的单向流程。RL、OPD 和数据回流 SFT 可以按评测结果交替使用；切换依据应是独立评测的边际收益，而不是预设 step 数。

可以用每单位算力的性能增益比较两种训练方式：

$$
\eta_m
=
\frac{\Delta\text{performance}}
{\Delta\text{training compute}+\Delta\text{sampling compute}}
$$

早期通常有 $\eta_{\mathrm{SFT}}>\eta_{\mathrm{RL}}$；当固定数据的边际收益下降、当前模型已经能产生可验证的成功轨迹时，可能变为 $\eta_{\mathrm{RL}}>\eta_{\mathrm{SFT}}$。[Will Brown](https://x.com/willccbb/status/2050038277454143918)将这个交叉称为 **tipping point**。

实际判断需要同时观察：

- 增加固定数据后的独立评测增益；
- rollout 的成功率与 group reward variance；
- verifier 的可靠性和 reward-hacking 风险；
- OPD teacher 的可用性；
- rollout、teacher scoring 和训练的总算力。

### OPD：Teacher Selection 与 KL Budget

Teacher Compatibility 先决定能否进行逐 token OPD：teacher 与 student 需要共享可对齐的 token space，并能在相同前缀上比较 next-token distribution。在满足这一条件后，还要在 teacher 能力和分布距离之间取舍。

更强但距离 student 过远的 teacher 可能：

- 在 student 当前 states 上给出极端 log-ratio；
- 把风格和 training recipe 差异一起传入 student；
- 使 KL 集中到少数 position–token 项；
- 引起 loss spike、entropy 快速下降或能力回退。

[Will Brown 的《On SFT, RL, and on-policy distillation》](https://x.com/willccbb/status/2050038277454143918)将 teacher 选择描述为 reward gain 与 KL distance 之间的权衡。如果训练采用 reverse KL，可以把这个选择写成带约束的目标：

$$
\max_{\pi_T}
\quad
\Delta R(\pi_T;\pi_\theta)
\qquad
\text{subject to}
\qquad
\mathbb E_{s\sim d_{\pi_\theta}}
\left[
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid s)
\|
\pi_T(\cdot\mid s)
\right)
\right]
\le \varepsilon
$$

$\Delta R$ 表示 teacher 相对当前 student 的潜在任务收益，$\varepsilon$ 是当前训练配置能够承受的 KL budget。这个预算不是通用常数；它取决于模型规模、学习率、batch size、loss 形式和 clipping。

![最优教师的 reward gain 与 KL Pareto 前沿](diagrams/posttrain-teacher-pareto.svg)

实际选择可以按以下顺序进行：

1. 检查 tokenizer、词表和输出格式是否兼容；
2. 在当前 student rollouts 上评估 teacher 的任务收益；
3. 测量训练所用 KL 或 log-ratio 的均值、高分位数和尾部；
4. 在 reward gain–KL Pareto frontier 上选择 teacher，并联合调整学习率、clipping 和 teacher temperature；
5. 对 MOPD 分别监控各 domain teacher 的流量、KL 和能力保留。

同族 teacher 或相邻训练阶段的 checkpoint 通常更容易满足 KL budget。能力最强的 teacher 不一定是当前 student 最合适的 teacher。

## Open-Source Model Training Pipelines

**Common Pipeline：Specialists → MOPD**

早期常见的链路是：

```text
Pretraining → SFT → RL → final model
```

DeepSeek V4、MiMo-V2-Flash、GLM-5.2 和 Kimi K3 已经转换到另外一种训练链路：

```text
Pretraining / mid-training
  → general SFT base
  → 分别训练 math、code、agent、chat、safety 等 specialists
  → 当前 student 生成 on-policy rollouts
  → 多个 specialist 在各自领域提供 token-level teacher signal
  → multi-teacher OPD / MOPD 合并为一个 final model
```

![Open-source models 中的 specialist training 与 OPD consolidation](diagrams/posttrain-expert-consolidation.svg)

这种结构的作用包括：

1. 不同领域最合适的训练方法不同：数学和代码适合 verifiable RL，写作和风格常常更适合 SFT 或 self-teacher；
2. 如果在同一个 checkpoint 上连续做很多轮 domain RL，后面的领域容易覆盖前面的能力；
3. weight averaging 很难处理行为分布差异，而 OPD 可以在当前学生 states 上逐 token 吸收多个 specialist；
4. 最终 checkpoint 因而可能是 **distillation consolidation 的产物，而不是最后一轮 RL checkpoint**。

这不是所有 open-source models 的统一模板。Qwen3 对旗舰模型采用顺序式的四阶段 post-training，并为小模型使用 strong-to-weak distillation；Kimi K3 则将三个任务领域与三个 reasoning-effort 档位组合成九个 RL experts，最后通过 MOPD 合并为统一模型。

### DeepSeek V4

依据 [DeepSeek V4 Technical Report](https://arxiv.org/abs/2606.19348) 和官方 [model collection](https://huggingface.co/collections/deepseek-ai/deepseek-v4)，公开流程可以整理为：

官方材料目前将这一代标为 preview；以下数字对应公开的 V4-Flash / V4-Pro checkpoints，而不是对未来所有 V4 版本的承诺。

#### 1. Pretraining 与 long-context training

- **DeepSeek-V4-Flash**：284B total parameters、13B activated parameters，训练约 32T tokens；
- **DeepSeek-V4-Pro**：1.6T total、49B activated，训练约 33T tokens；
- 使用 DeepSeekMoE、Multi-Token Prediction（MTP）以及 CSA/HCA hybrid attention；
- 数据包含 math、code、web、long documents，并在 mid-training 注入 agentic data；
- sequence length 逐步从 4K 扩展到 16K、64K，最终到 1M。

#### 2. 分领域 specialist training

从同一个较强 base 出发，为 math、coding、agent、instruction following 等领域分别训练 specialists。典型过程是：

```text
domain SFT
  → 用该领域 prompts、environment 和 reward 做 GRPO
  → 得到 domain specialist
```

报告还披露了针对不同 reasoning effort 的独立配置，例如 `think/high/max` 使用不同 context window、length penalty 和 RL setting。这些 reasoning effort 对应独立的训练配置，而非仅在 inference 时替换 prompt。

#### 3. Multi-teacher OPD 作为最终整合阶段

DeepSeek V4 把 V3.2 最后的 mixed RL stage **整体替换为 OPD**：

```text
统一 student rollout
  → 选择对应领域的 expert teachers
  → 计算 student || expert 的 reverse KL
  → 对十多个 teachers 的目标加权
  → 得到最终 unified checkpoint
```

目标可以写成：

$$
\mathcal L_{\text{V4-OPD}}
=
\sum_{i=1}^{N}w_i\,
D_{\mathrm{KL}}
\left(
\pi_\theta(\cdot\mid s)
\;\|\;
\pi_{T_i}(\cdot\mid s)
\right),
\qquad N>10
$$

DeepSeek V4 的最终 checkpoint 是一个通过 on-policy distillation 吸收多个 SFT / RL 专家能力的 unified student。

> **公开信息边界：** 报告披露了 domain 类型、GRPO、教师数量级和 OPD 结构，但没有公开完整 prompt mixture、每个 teacher 的权重、所有 reward 实现和训练超参数。

### GLM-5.2

GLM-5.2 需要分两层理解：

- [GLM-5 Technical Report](https://arxiv.org/abs/2602.15763) 公开了 GLM-5 family 的完整 base pipeline；
- [GLM-5.2 官方 blog](https://z.ai/blog/glm-5.2) 和 [model card](https://huggingface.co/zai-org/GLM-5.2) 公开了 5.2 的增量变化，但没有重新披露所有 pretraining 细节。

以下内容区分“GLM-5 family 已公开流程”和“GLM-5.2 明确新增的内容”。

#### 1. GLM-5 family 的 base pipeline

GLM-5 报告披露：

- 744B total parameters、40B activated parameters；
- 约 28.5T pretraining tokens；
- context 从 4K 逐步扩展到 200K，并在 mid-training 适配 DSA sparse attention；
- SFT 覆盖 general chat、reasoning、coding 和 agent tasks，支持 interleaved thinking、preserved thinking 与 turn-level thinking。

Post-training 依次包括：

```text
SFT
  → reasoning RL：GRPO + IcePop，math / science / code / tool-integrated reasoning
  → agentic RL：异步 rollout、TITO 与双侧 importance clipping
  → general RL：对齐通用对话与人类偏好
  → on-policy cross-stage distillation：恢复并整合前面阶段的能力
```

最后的 cross-stage distillation 把前面 SFT / RL checkpoints 当作 teachers，并混合它们各自训练阶段的 prompts。它本质上已经是 multi-stage teacher consolidation，而不是简单保留最后一次 RL 的权重。

#### 2. GLM-5.2 明确披露的变化

GLM-5.2 官方材料新增了几项关键信息：

- context 扩展到稳定的 1M；在 128K mid-training 阶段开始引入 **IndexShare**，让每 4 个 DSA sparse-attention layers 共享 indexer；
- 扩大 agentic RL 的任务领域、环境规模和 trajectory complexity；
- 对带 compaction 的 long-horizon agent trajectories，从 group-wise optimization 转向 **critic-based PPO**，以 token-level loss 处理长度不同的 sub-trajectories；
- coding RL 使用 rule filter + LLM judge，并在 rollout 期间拦截 reward-hacking tool calls、返回 dummy result 后继续轨迹，避免直接截断导致错误学习；
- 最终通过并行 OPD 合并 **十多个 expert models**，官方称 consolidation 约耗时两天。

因此 GLM-5.2 的公开训练主线可以概括为：

![GLM-5.2 公开训练流程：从 GLM-5 family foundation、长上下文适配和 General SFT，分别形成 reasoning、agentic coding 与 general experts，最后通过 parallel multi-expert OPD 合并为最终模型](diagrams/glm52-training-pipeline.svg)

图中的 reasoning、agentic / coding 和 general 分支表示 **specialist 或 cross-stage checkpoint 的来源**，并不表示官方披露了所有 experts 的名称或严格并行的完整训练时序。可以确认的是，GLM-5.2 扩展了 agentic RL，针对带 compaction 的 long-horizon trajectories 使用 critic-based PPO，并最终通过 slime 并行 OPD 合并十多个 expert models。

> **公开信息边界：** 28.5T 是 GLM-5 report 对 base model 的披露；GLM-5.2 blog 没有给出一套新的完整 token 总量和数据配比，因此不应把 28.5T 直接写成 GLM-5.2 的精确训练量。

### Kimi K3

[Kimi K3 Technical Report](https://arxiv.org/abs/2607.24653) 于 2026 年 7 月 27 日发布。报告明确披露了三阶段 post-training pipeline：

```text
SFT cold start
  → 3 个任务领域 × 3 个 reasoning-effort 档位的 RL
  → 9 个 domain-and-effort experts
  → Multi-Teacher On-Policy Distillation（MOPD）
  → unified Kimi K3
```

#### 1. Pretraining 与 long-context extension

- 2.8T total parameters、104B activated parameters，Stable LatentMoE 每个 token 激活 16 / 896 个 routed experts；
- 使用 69 层 Kimi Delta Attention、24 层 Gated MLA 和 Attention Residuals；
- MoonViT-V2 与语言模型从头联合训练，形成 native vision；
- pretraining context 从 8K 扩展到 64K，cooldown 阶段再从 256K 扩展到 1M；
- 报告公开了 Web Text、Code、Mathematics、Knowledge 和 vision 等数据类型，但没有公布总训练 token 数。

#### 2. SFT cold start

SFT 用来建立后续 RL 所需的基础 agent 行为。训练轨迹由此前 Kimi 系列的 domain-specialized models 合成，再经过多阶段验证和 human-in-the-loop annotation，并统一序列化为 XTML chat format。数据重点覆盖 adaptive reasoning、tool calling 和 long-horizon agent execution。

从 SFT 开始，MoE expert weights 就采用 MXFP4、输入 activations 使用 MXFP8 的 quantization-aware training（QAT）。报告说明 QAT 持续覆盖 SFT 和 RL，使 rollout、训练与最终部署使用一致的量化配置。

#### 3. Domain × reasoning-effort RL

Kimi K3 没有为每个小任务分别保留一个 expert，而是划分三个较宽的训练领域：

| RL 领域 | 主要任务 |
|---|---|
| General tasks | 通用经验、视觉、推理、faithfulness、搜索和知识工作 |
| General agents | long-horizon assistant、deep research 和段落级写作 |
| Coding agents | software engineering、coding、GPU kernel 和 web development |

每个领域分别训练 `low`、`high`、`max` 三种 reasoning effort，因此一共形成 $3\times3=9$ 个 experts。

Reasoning effort 不是只在推理时切换 prompt。RL 会先训练 token budget 较宽的 `max` expert，再逐步降低每道题的 budget multiplier，得到 `high` 和 `low` experts。超过预算的 trajectory 会得到 $-1$ reward：通用任务统计 thinking tokens，agentic 任务统计 reasoning 与 tool-call arguments 在内的累计输出 token。

长时 agent rollout 可能跨越多轮训练迭代。Kimi K3 使用 partial rollout：达到一定比例的已完成轨迹后就开始优化，未完成轨迹保存状态并在下一轮继续。由此产生的 stale trajectories 通过 per-token regularization 限制策略更新幅度。对缺少确定性 verifier 的通用任务，则使用 Agentic Generative Reward Model，通过生成 rubric 后进行 tournament-style binary comparison，并额外限制冗长输出。

#### 4. MOPD consolidation

MOPD 把九个 specialist checkpoints 合并为一个同时支持多个领域和 effort 档位的最终模型。对领域 $d$ 和 reasoning effort $e\in\{\text{low},\text{high},\text{max}\}$ 的训练样本，系统选择对应的 expert $\pi_{\text{teacher}}^{(d,e)}$。Student 生成 on-policy rollout 后，每个已采样 token 获得：

$$
r_{\text{OPD}}^{d,e}(y_t)
=
\operatorname{clip}
\left(
\operatorname{sg}
\left[
\log
\frac{
\pi_{\text{teacher}}^{(d,e)}(y_t\mid x,y_{<t})
}{
\pi_\theta(y_t\mid e,x,y_{<t})
}
\right],
-R_{\max},
R_{\max}
\right)
$$

其中 $\operatorname{sg}$ 表示把这一 log-ratio 当作固定 reward：不直接沿 ratio 对 teacher 或 student 求导，student 通过外层 RL objective 更新；$R_{\max}$ 则限制单个 token 的极端 advantage。这个目标使用 **student 实际采样 token 上的 log-probability ratio**，不是比较整个词表的 full-vocabulary KL。报告也实验了更细的 top-$k$ distillation，但没有观察到明显的收敛或最终性能优势。

因此，Kimi K3 的最终 checkpoint 可以明确归类为 **domain-and-effort specialists 经 MOPD consolidation 得到的 unified model**，而不是最后一个 RL expert，也不是简单的权重合并。

> **公开信息边界：** 报告仍未给出 pretraining 总 token 数、完整的数据配比、所有 reward 的实现细节和 MOPD prompt mixture；已能确认的是 SFT、九个 RL experts、sampled-token OPD reward 和最终 MOPD consolidation 的主线。

### MiMo-V2-Flash

依据 [MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780) 和官方 [GitHub repo](https://github.com/XiaomiMiMo/MiMo-V2-Flash)，它的流程最清楚地展示了 **MOPD（Multi-Teacher On-Policy Distillation）**。

#### 1. Pretraining

- 309B total parameters、15B activated parameters 的 MoE；
- 约 27T pretraining tokens；
- native context 32K，再扩展到 256K；
- hybrid sliding-window / global attention，比例约为 5:1；
- 使用 MTP，一方面改善训练目标，另一方面加速 post-training rollout。

#### 2. General SFT 与 domain teachers

第一阶段在数百万高质量样本上做 SFT，覆盖 chat、reasoning、code、agent，以及 thinking / non-thinking 两种行为。

随后各领域独立训练 teacher：

- math、code、search、tool use、general reasoning、safety 等领域可以使用各自的 RL environment 和 verifier；
- 但 teacher 不一定都来自 RL，也可以直接使用 SFT checkpoint 或 student 自己；
- 最佳 teacher 的选择依据是该领域的 held-out performance，而不是固定认定“RL teacher 一定最好”。

#### 3. MOPD

MOPD 让统一 student 生成 rollout，再由对应 domain teacher 给 token-level KL reward。它不是静态地收集 teacher answers，也不是直接 merge weights。

MiMo 的 ablation 很能说明 teacher 选择的 domain dependence：

| 领域 / benchmark | 最佳 teacher 类型 | teacher | MOPD student | 观察 |
|---|---|---:|---:|---|
| Math / AIME | RL | 93.9 | 94.1 | student 略超 teacher |
| Code / LiveCodeBench | RL | 82.6 | 83.2 | student 略超 teacher |
| Tool / Tau2 | RL | 79.6 | 80.3 | student 略超 teacher |
| Creative writing | Self | 90.1 | 86.2 | consolidation 有损失 |
| BrowseComp | SFT | 51.7 | 45.4 | 最佳 teacher 不是 RL |

MOPD 的价值在于用一个 checkpoint 取得更好的整体 Pareto trade-off，而不要求每个 domain 都超过最强 teacher。

### Qwen3

[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) 披露了旗舰模型与轻量模型两条不同的 post-training 路线。Qwen3 系列权重以 Apache 2.0 发布；较新的 Qwen API preview 如果没有同步公开权重和技术报告，不在本节中替代这套可核查流程。

旗舰模型采用四个顺序阶段：

```text
Long-CoT cold-start SFT
  → reasoning RL：在 math、code 等可验证任务上使用 GRPO
  → thinking-mode fusion SFT：混合 thinking / non-thinking 数据
  → general-domain RL：补充 instruction following、偏好和通用能力
```

这条路线不是多 specialist OPD consolidation。它先用 SFT 建立推理格式，再用 RL 提升可验证推理能力，然后通过一次 mixed-mode SFT 把 thinking 和 non-thinking 行为合入同一 checkpoint，最后进行通用领域 RL。

Qwen3 的小模型则使用 **strong-to-weak distillation**：

- 大模型向小模型提供离线数据与 logits；
- 报告同时比较 off-policy 与 on-policy knowledge transfer；
- 直接蒸馏相较让每个小模型重复完整四阶段训练，只使用约 $1/10$ 的 GPU hours，并同时改善 Pass@1 与 Pass@64。

因此，Qwen3 在本文框架中的位置是：**大模型用 SFT + RL 生产能力，小模型再通过 off-policy / on-policy distillation 吸收大模型能力。**
### Pipeline Comparison

| 模型 | Pretraining / context | Specialist 来源 | Final consolidation | 最终 checkpoint 的性质 |
|---|---|---|---|---|
| DeepSeek V4 | Flash 32T / Pro 33T；最长 1M | domain SFT + GRPO；不同 reasoning effort 独立配置 | 十多个 teachers 的 weighted multi-teacher OPD | OPD consolidated model |
| GLM-5.2 | 继承 GLM-5 family；IndexShare；最长 1M | reasoning RL、agentic RL、critic-based PPO、general alignment | 十多个 experts 的 parallel OPD | cross-stage / cross-expert consolidated model |
| Kimi K3 | 未披露 token 总量；8K → 64K pretraining，256K → 1M cooldown | SFT cold start；3 个领域 × low / high / max RL，共 9 个 experts | 使用 clipped sampled-token log-ratio 的 MOPD | domain-and-effort experts consolidated model |
| MiMo-V2-Flash | 27T；32K → 256K | general SFT 后，按领域选择 RL / SFT / self teacher | MOPD | 多领域 Pareto compromise |
| Qwen3 | 36T；pretraining 4K → 32K，部分模型推理支持 128K | flagship 依次经过 cold-start SFT、reasoning RL、mode-fusion SFT、general RL | 小模型使用 off-policy + on-policy strong-to-weak distillation | flagship 为四阶段 checkpoint；小模型为 distilled checkpoint |

五种 models 展示了两类 training pipelines：

1. DeepSeek V4、MiMo-V2-Flash、GLM-5.2 和 Kimi K3 使用 RL / SFT 形成 specialists，再通过 OPD 类方法整合能力；
2. Qwen3 对旗舰模型采用顺序式 SFT / RL，对小模型使用 strong-to-weak distillation；
3. Kimi K3 进一步把 specialist 轴明确拆成“任务领域 × reasoning effort”，让 MOPD 同时负责能力和计算预算的合并；
4. 这些案例不能推出“所有前沿模型都采用 OPD”，具体结论仍应以每个模型公开的训练报告为准。

## 训练实践

只看最终 reward 不足以诊断这些方法。

### Training Metrics

**所有方法**

- 独立验证集上的任务成功率；
- 输出长度、格式和无效回答率；
- 与初始化模型的 KL；
- 训练 loss 与评测 reward 的一致性；
- 能力提升过程中的通用能力回退幅度。

**RL / GRPO**

- 每组 rollout 的 reward 均值、方差和全零比例；
- advantage 的均值、标准差和极值；
- 有效样本比例；
- importance ratio / clipping fraction；
- reward hacking 与 verifier 漏洞；
- batch size 对噪声方向相消的充分程度。

**OPD / MOPD**

- teacher–student reverse KL；
- 教师偏好 token 与学生支持集的重叠程度；
- teacher log-prob 请求与 rollout 的版本一致性；
- 教师信号中能力迁移与格式模仿的占比；
- KL 收敛状态与目标 benchmark 的平台期；
- 多教师场景下各领域增益在 consolidation 后的保留率；
- 不同 teacher 之间的 gradient conflict 与 routing imbalance。

对 full-vocabulary distillation，还可以定义简单的梯度集中度指标：

$$
C_k
=
\frac{\text{top-}k\text{ 梯度贡献项之和}}
{\text{该样本全部梯度贡献项之和}}
$$

当 $C_1$ 或 $C_5$ 突然接近 1 时，说明更新正在被极少数“生成位置 × 候选 token”项支配，即使平均 KL 看起来并不大。

### Common Failure Modes

以下模式会让训练指标看似正常，却使优化目标或数据分布偏离预期。

**把冻结后的 RFT 数据当成 on-policy。**

本文沿用 [Will Brown 的《On SFT, RL, and on-policy distillation》](https://x.com/willccbb/status/2050038277454143918)中的用法，把 SFT-RS / RFT 理解为“生成—验证—筛选—SFT”。候选即使由当前模型生成，一旦被冻结并训练多个 steps，参数更新阶段仍会逐渐变成 off-policy。

**把 on-policy 当成无偏。**

On-policy 只说明采样来自当前策略。OPD 是 on-policy，但更新仍被 teacher distribution 定向拉动，因此存在 teacher bias。

**把 dense supervision 当成低方差。**

逐 token 蒸馏每个位置都有分布信号，但极端 teacher–student divergence 仍可能让少数项主导更新。

**Teacher 偏好的行为不在 student support 内。**

如果教师偏好的行为在学生当前分布中概率几乎为零，学生 rollout 很难访问到相关状态。此时通常需要：

- 先做 SFT / mid-training；
- 加强探索；
- 使用 forward-KL 或数据标签注入支持；
- 调整 hint，让教师不要离学生过远。

**Verifier 与真实目标错位。**

RL 的上限受 verifier 限制。如果 reward 不完整、可被 hack 或与真实目标错位，RL 只会更高效地优化错误目标。

### Compute Cost

三种主方法训练一条样本时的主要计算可以概括为：

| 方法 | Sampling | Scoring forward | Training forward / backward | 主要额外成本 |
|---|---|---|---|---|
| SFT | 无在线 rollout | 无 | student forward + backward | 固定数据的生成和清洗 |
| RL | student rollout | verifier / reward model | student forward + backward | 多条采样、环境执行与 reward evaluation |
| OPD | student rollout | teacher no-grad forward | student forward + backward | teacher logits、通信和多教师 routing |

因此单个训练 sample 上，OPD 通常比 SFT 更耗时：它需要 student rollout、带梯度的 student scoring forward、teacher scoring forward 和 student backward。Rollout 期间虽然已经产生 next-token logits，但推理过程通常不保留训练计算图，所以训练时仍需重算 student logits。

OPD 的 teacher 不必自回归生成答案，只需一次性读取 `prompt + student rollout` 并做 causal forward，这部分更接近并行 prefill。它通常比“让 teacher 重新采样完整答案”便宜，但并不意味着总成本低于 SFT。

Thinking Machines 在特定 AIME’24 设置中估算 OPD 相对外推的 SFT-2M baseline 有 **9×–30×** 的 compute reduction；9× 不计或摊销了 teacher 生成 SFT 数据的成本，30× 将其计入。该结果衡量“达到同一目标分数的总成本”，不是每个 step 的成本，也不是所有任务的固定倍率。[Thinking Machines 实验报告](https://thinkingmachines.ai/blog/on-policy-distillation/#on-policy-distillation)

### Engineering Considerations

- **Tokenizer and vocabulary**：full-vocabulary OPD 最适合同 tokenizer 的 teacher / student；跨 tokenizer 需要额外对齐目标。
- **Version alignment**：rollout、student logits、teacher logits 与 optimizer step 必须记录 checkpoint version，避免 stale data 被误当作 on-policy。
- **Loss masks**：只在 completion 与有效 rollout tokens 上计算 loss，确认 shifted positions 与 causal logits 对齐。
- **Numerical stability**：监控 log-ratio、KL tails、clipping fraction、entropy 和 gradient norm；teacher logits 可以使用 temperature 或 top-$k$ 压缩，但会改变目标分布。
- **RL throughput**：将 rollout、environment execution、reward evaluation 与 training pipeline 解耦时，需要控制 policy lag 和 importance ratios。
- **MOPD routing**：按 domain 和 reasoning effort 选择 teacher，并监控各 teacher 的流量、权重和能力保留，避免高频领域覆盖低频领域。
- **Reproducibility**：记录 prompt mixture、sampling temperature、reward / verifier version、teacher checkpoint 和 decoding configuration；这些设置往往比算法名称本身更能解释复现实验的差异。

## 总结

全文的主要结论包括：

1. State visitation distribution 决定模型在哪些前缀上训练；cross-entropy、KL 和 reward objective 决定在这些前缀上如何移动 token probability。
2. SFT 使用固定数据和逐 token hard labels，适合建立初始行为；RFT 通过 verifier 提高固定数据的正确率。
3. RL 使用当前模型的 rollout 和结果反馈，可以搜索固定示范中没有出现的策略，但 credit assignment、方差和 rollout 成本较高。
4. OPD 在当前模型的 states 上匹配 teacher next-token distribution，兼具 on-policy coverage 和稠密监督，但训练方向受 teacher 质量与分布距离约束。
5. KL 方向决定各类 token 分歧的权重，gradient geometry 决定这些信号在有限 batch 中的方差和集中度。
6. 实际 Pipeline 通常分阶段组合 SFT、RFT、RL 和 OPD；切换依据是独立评测的边际收益、反馈可靠性、teacher 的 KL budget 和总训练成本。

## 参考资料

- Will Brown：[On SFT, RL, and on-policy distillation](https://x.com/willccbb/status/2050038277454143918)
- Hugging Face TRL：[SFT Trainer](https://huggingface.co/docs/trl/en/sft_trainer)
- Shao et al.：[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)
- Nrehiew：[SFT, RL, and On-Policy Distillation: A Distributional View](https://nrehiew.github.io/blog/sft_rl_opd/)
- Kevin Lu & Thinking Machines Lab：[On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Agarwal et al.：[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649)
- DeepSeek-AI：[DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](https://arxiv.org/abs/2606.19348)
- Xiaomi MiMo Team：[MiMo-V2-Flash Technical Report](https://arxiv.org/abs/2601.02780)
- Z.ai：[GLM-5: From Vibe Coding to Agentic Engineering](https://arxiv.org/abs/2602.15763)
- Qwen Team：[Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- Kimi Team：[Kimi K3: Open Frontier Intelligence](https://arxiv.org/abs/2607.24653)
- Moonshot AI：[Kimi K3 官方代码与模型仓库](https://github.com/MoonshotAI/Kimi-K3)
- Z.ai：[GLM-5.2 官方 blog](https://z.ai/blog/glm-5.2)
