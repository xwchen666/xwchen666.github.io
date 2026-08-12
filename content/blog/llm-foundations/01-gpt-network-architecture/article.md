# 机器学习科普：GPT 网络结构

## 目录

- [GPT](#gpt)
  - [GPT、Transformer 与 GPT-2](#gpttransformer-与-gpt-2)
  - [Architecture Overview](#architecture-overview)
  - [逐层看一次 GPT-2 前向传播](#逐层看一次-gpt-2-前向传播)
    - [Tokenizer](#1-tokenizer)
    - [Embedding](#2-embedding)
    - [Position Embedding](#3-position-embedding)
      - [RoPE](#31-rope-rotary-position-embedding)
    - [Decoder Block](#4-decoder-block)
      - [LayerNorm](#41-layernorm)
      - [Causal Masked Multi-Head Self-Attention](#42-causal-masked-multi-head-self-attention)
      - [MLP 与 FFN](#43-mlp-与-ffn)
      - [Residual Connection 与 Residual Stream](#44-residual-connection-与-residual-stream)
    - [重复多个 Decoder Blocks](#5-重复多个-decoder-blocks)
    - [Final LayerNorm 与 LM Head](#6-final-layernorm-与-lm-head)
- [训练与推理](#训练与推理)
  - [训练目标](#训练目标)
  - [使用 TRL 训练 GPT-2](#使用-trl-训练-gpt-2)
  - [自回归推理](#自回归推理)
    - [使用 vLLM 推理](#使用-vllm-推理)
    - [使用 SGLang 推理](#使用-sglang-推理)
  - [KV Cache：为什么生成时要缓存 K 和 V](#kv-cache为什么生成时要缓存-k-和-v)
  - [参数量与 FLOPs](#参数量与-flops)
- [从 GPT-2 到现代开源大模型](#从-gpt-2-到现代开源大模型)
  - [Attention 的常见变化](#attention-的常见变化)
    - [MHA、GQA、MQA 与 MLA](#mhagqamqa-与-mla)
    - [Full、Sliding Window、Sparse 与 Linear Attention](#fullsliding-windowsparse-与-linear-attention)
  - [DeepSeek V4](#deepseek-v4)
  - [Qwen3.5](#qwen35)
  - [GLM-5.2](#glm-52)
- [附录：重要名词解释](#附录重要名词解释)

---

## GPT

> **本章论文**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Improving Language Understanding by Generative Pre-Training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [Language Models are Unsupervised Multitask Learners（GPT-2）](https://cdn.openai.com/better-language-models/language-models.pdf)  
> **本章代码**：[Tensor2Tensor](https://github.com/tensorflow/tensor2tensor) · [OpenAI GPT-2](https://github.com/openai/gpt-2) · [nanoGPT](https://github.com/karpathy/nanoGPT)

### GPT、Transformer 与 GPT-2

> **本节参考**：[Transformer 论文](https://arxiv.org/abs/1706.03762) · [原始 Transformer 代码 Tensor2Tensor](https://github.com/tensorflow/tensor2tensor) · [GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf) · [GPT-2 官方代码](https://github.com/openai/gpt-2) · [nanoGPT](https://github.com/karpathy/nanoGPT)

**Transformer** 是一种由 Attention 和逐位置 Feed-Forward Network 组成的序列模型架构。2017 年的原始论文 [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 用它完成机器翻译，并以 Self-Attention 取代当时常用的循环网络和卷积序列模型。

原始 Transformer 包含 Encoder 和 Decoder：Encoder 读取源语言，Decoder 读取已生成的目标语言，并通过 Cross-Attention 访问 Encoder 输出。下面是论文中的原始结构图。

![Attention Is All You Need 论文中的 Transformer 架构图](diagrams/transformer-original-architecture.png)

**GPT（Generative Pre-trained Transformer）** 使用 Decoder-only Transformer：不包含 Encoder 和 Encoder-Decoder Cross-Attention，核心 Attention 模块是 **Causal Masked Self-Attention**。Causal Mask 保证位置 $t$ 只能读取自己和左侧位置，不能在预测时看到未来 token。

GPT 预训练的核心目标是 **next-token prediction**：给定左侧 token，预测下一个 token。大多数现代 Decoder-only 生成式 LLM 在预训练阶段都使用这一目标。

OpenAI 在 **2019 年 2 月 14 日**发布 GPT-2 论文、代码和 124M 参数的小模型，随后分阶段开放更大的模型，并在 **2019 年 11 月 5 日**发布完整的 1.5B 参数版本。[GPT-2 首次发布说明](https://openai.com/index/better-language-models/)与[完整模型发布说明](https://openai.com/index/gpt-2-1-5b-release/)记录了这一过程。

GPT-2 很适合用来理解 Decoder-only GPT 的基本结构：它使用 learned Position Embedding、标准 Multi-Head Attention 和 Dense MLP，尚未加入 RoPE、GQA、MoE 等现代模型中的额外机制；官方同时发布了论文、代码和多种规模的权重。由于组件较少，论文概念、参数形状和实现代码容易逐一对应，小配置也方便实际运行和观察。

GPT-2 包含：

1. Token Embedding 和 learned Position Embedding；
2. 多个 Pre-Norm Decoder Blocks：LayerNorm 放在 Attention 或 MLP 之前；
3. 每个 Block 中的 Causal Masked Multi-Head Self-Attention 和 MLP/FFN；
4. Final LayerNorm 与 LM Head；
5. Token Embedding 与 LM Head 的权重共享。

**nanoGPT 是一个精简的 PyTorch GPT-2 实现。** 它的默认模型结构、GPT-2 BPE tokenizer、权重导入和复现实验都直接对应 GPT-2。

- [OpenAI `gpt-2`](https://github.com/openai/gpt-2) 是 GPT-2 的官方 TensorFlow 实现；
- [nanoGPT](https://github.com/karpathy/nanoGPT) 是便于阅读和修改的精简 PyTorch 实现之一，可以加载 GPT-2、GPT-2 Medium、Large 和 XL 权重；
- nanoGPT 也支持自定义层数、宽度和数据集，从头训练同类的 Decoder-only GPT。

### Architecture Overview

> **本节参考**：[GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf) · [OpenAI GPT-2 代码](https://github.com/openai/gpt-2) · [nanoGPT `model.py`](https://github.com/karpathy/nanoGPT/blob/master/model.py)

GPT-2 的输入是形状为 $[B,T]$ 的 token IDs。经过 Embedding 后，主数据流变成 $[B,T,C]$ 的 hidden states。多个 Decoder Blocks 不改变这个形状，最后 LM Head 将 $C$ 维映射到词表大小 $V$，得到 $[B,T,V]$ 的 logits。

先从整体看，GPT 使用 Transformer 的 Decoder 结构，并通过 Causal Masked Self-Attention 从左向右生成 token。此时先识别输入、重复的 Decoder Blocks 和输出三个部分；图中右侧的 Block 内部结构会在后面逐层展开。

![GPT-2 完整网络结构及其 nanoGPT 模块名称](diagrams/nanogpt-architecture.svg)

用 nanoGPT 的模块名称表示，完整前向计算可以概括为：

```python
tok_emb = wte(token_ids)           # [B, T] -> [B, T, C]
pos_emb = wpe(positions)           # [T]    -> [T, C]
x = dropout(tok_emb + pos_emb)

for block in blocks:
    x = block(x)                    # [B, T, C] -> [B, T, C]

x = ln_f(x)
logits = lm_head(x)                # [B, T, C] -> [B, T, V]
```

阅读后面的图和代码时，可以同时标注三类信息：张量的形状、操作是否让不同 token 交换信息，以及操作是否包含可训练参数。

例如 Linear、Embedding 和 LayerNorm 包含训练得到的参数；Reshape、Causal Mask、Residual Add 和 Softmax 本身没有需要训练的权重矩阵。

### 逐层看一次 GPT-2 前向传播

> **本节参考**：[GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf) · [OpenAI GPT-2 代码](https://github.com/openai/gpt-2) · [nanoGPT `model.py`](https://github.com/karpathy/nanoGPT/blob/master/model.py)

先约定四个常用维度：

| 符号 | 含义 | GPT-2 small 配置 |
|---|---|---:|
| $B$ | batch size，一次处理的序列数量 | 由训练或推理配置决定 |
| $T$ | 每条序列的 token 数量 | 最大 1024 |
| $C$ | hidden size，每个 token 向量的宽度 | 768 |
| $V$ | tokenizer 的词表大小 | 50257；nanoGPT 常填充到 50304 |

**贯穿 GPT 各层的主要张量是 hidden states，形状通常保持为 $[B,T,C]$。每经过一层，形状基本不变，但向量中的信息会发生变化**。

#### 1. Tokenizer

[Tokenizer](https://platform.openai.com/tokenizer) 不属于 Transformer 网络本身。它在模型计算开始前把字符串切成 token，并使用词表将每个 token 映射为整数 ID。可以在 [OpenAI Tokenizer](https://platform.openai.com/tokenizer) 中直接观察文本如何被切分；OpenAI 的 [token 说明](https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them)也给出了可视化入口和计数方法。

Token ID 只是词表中的行号。ID 1000 不表示它比 ID 10 更重要，也不表示两个相近的 ID 具有相近语义。

$$
I\in\mathbb{N}^{B\times T}
$$

不同模型可能使用不同 tokenizer，因此同一段文字在不同模型中可能得到不同的 token 数量。

#### 2. Embedding

GPT-2 的 Token Embedding 是一个形状为 $[V,C]$ 的参数表；nanoGPT 中对应 `wte`。模型使用 token ID 选择对应的行：

$$
X_{token}=W_{te}[I]
\in\mathbb{R}^{B\times T\times C}
$$

这是查表操作，不是把 token ID 当成普通数值进行矩阵乘法。真正进入神经网络的是查出的 $C$ 维连续向量。

同一个 token 无论位于第 1 个还是第 100 个位置，查出的 Token Embedding 都相同，因此还需要单独加入位置信息。

#### 3. Position Embedding

GPT-2 使用 learned Position Embedding。它为位置 $0$ 到 $T-1$ 分别保存一个 $C$ 维向量；nanoGPT 中对应 `wpe`：

$$
X_0=W_{te}[I]+W_{pe}[0:T]
$$

$X_0$ 是进入第一个 Decoder Block 的初始 hidden states。随后还会应用 embedding dropout。

> **Dropout** 在训练时以概率 $p$ 随机将部分 activation 置零，并对保留的值进行缩放；推理时关闭。它不改变张量形状，主要用于降低特征之间的过度依赖和过拟合。GPT-2 不只在 Embedding 后使用 Dropout，也在 Attention 和 MLP 的输出路径中使用。参见 [Dropout 论文](https://jmlr.org/papers/v15/srivastava14a.html)与 [nanoGPT `model.py`](https://github.com/karpathy/nanoGPT/blob/master/model.py)。

![从文本、token IDs 到 GPT-2 初始 hidden states](diagrams/gpt-token-to-hidden.svg)

#### 3.1 RoPE（Rotary Position Embedding）

> **论文**：[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)  
> **代码**：[RoFormer 官方代码](https://github.com/ZhuiyiTechnology/roformer)

许多现代 Decoder-only LLM 使用 **RoPE**。它不把位置向量加到 Token Embedding，而是在每个 Attention head 中，将 Q 和 K 的相邻特征两两分组，在二维平面内按 token 位置旋转。标准 RoPE 不旋转 V。

RoPE 的出发点是让 Attention 更直接地利用**相对位置**。learned absolute Position Embedding 为每个绝对位置保存一个向量，但 Query 与 Key 的点积并不会天然只由二者的距离决定。RoPE 把绝对位置编码成旋转角度，使位置 $m$ 的 Query 与位置 $n$ 的 Key 做点积时，位置部分自然表现为相对位移 $n-m$。

对于第 $i$ 个二维特征对，位置 $m$ 使用角度 $m\theta_i$：

$$
R(m\theta_i)=
\begin{bmatrix}
\cos(m\theta_i) & -\sin(m\theta_i)\\
\sin(m\theta_i) & \cos(m\theta_i)
\end{bmatrix}
$$

RoPE 位于 Q/K 线性投影之后。设位置 $m$ 和 $n$ 的输入分别为 $x_m$、$x_n$，先得到普通的 Query 与 Key，再分别按各自位置旋转：

$$
q_m=W_qx_m,\qquad k_n=W_kx_n
$$

$$
\widetilde q_m=R_mq_m,\qquad
\widetilde k_n=R_nk_n
$$

Attention 实际使用旋转后的 $\widetilde q_m$ 与 $\widetilde k_n$ 做点积：

$$
s_{m,n}
=\frac{\widetilde q_m^T\widetilde k_n}{\sqrt{d_h}}
=\frac{q_m^TR_m^TR_nk_n}{\sqrt{d_h}}
=\frac{q_m^TR_{n-m}k_n}{\sqrt{d_h}}
$$

标准实现的计算顺序是“投影 Q/K → 分别应用 RoPE → 点积”。最后一个式子是同一计算的代数等价形式，用来说明分数中的位置关系只与 $n-m$ 有关；它不是在点积之后再追加一次旋转。融合实现可以把旋转与点积合并到同一个 kernel，但数学结果不变。[RoFormer 论文](https://arxiv.org/abs/2104.09864)给出了完整推导。

真实模型的 head dimension 通常远大于 2。例如 $d_h=128$ 时，RoPE 将向量拆成 64 对：$(0,1)$、$(2,3)$、……、$(126,127)$。每一对独立执行一次二维旋转，并使用不同频率。以 $d_h=6$ 为例，三个二维旋转可以写成：

$$
R_m=\operatorname{diag}\!\left(
R(m\theta_0),R(m\theta_1),R(m\theta_2)
\right)
$$

这就是 **block-diagonal（分块对角）矩阵**：三个 $2\times2$ 旋转矩阵沿主对角线排列，其余位置全为 0。矩阵乘法不会把不同特征对混在一起，每一对只在自己的二维平面内旋转。

![RoPE 将高维 Q、K 拆成多个二维特征对并分别旋转](diagrams/rope-block-diagonal-rotation.svg)

RoPE 的位置变换与内容投影来自两套不同机制。Q、K 由可训练的 Linear 权重生成；随后使用的频率 $\theta_i$ 则由维度编号和 `rope_theta`（base frequency）按固定公式确定，token 位置 $m$ 决定旋转角度 $m\theta_i$。因此标准 RoPE 不需要像 learned Position Embedding 那样额外维护一张可训练的位置参数表。

![GPT-2 learned Position Embedding 与 RoPE 对比](diagrams/rope-position-rotation.svg)

GPT-2 的 learned Position Embedding 在第一个 Decoder Block 之前与 Token Embedding 相加；RoPE 则进入 Attention 后执行 $q_m=W_qx_m$、$k_m=W_kx_m$，再计算 $\widetilde q_m=R_mq_m$、$\widetilde k_m=R_mk_m$。

#### 4. Decoder Block

GPT-2 使用 **Pre-Norm Block**：LayerNorm 位于 Attention 或 MLP 之前。一个 Block 按以下顺序更新 hidden states：

1. `LayerNorm → Causal Masked Self-Attention → Residual Add`；
2. `LayerNorm → MLP/FFN → Residual Add`。

下面先解释 LayerNorm、Attention 和 MLP/FFN 分别计算什么，最后再用 Residual Connection 把两个子层连接成完整的 Block。

##### 4.1 LayerNorm

> **论文**：[Layer Normalization](https://arxiv.org/abs/1607.06450) · [GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf)

随着网络加深，residual stream 会不断叠加 Attention 和 MLP 的更新，activation 的数值尺度也会变化。LayerNorm 将每个 token 的特征重新调整到稳定的尺度，降低后续子层对输入幅值的敏感性，使优化过程更稳定。由于统计量在每个 token 内部独立计算，LayerNorm 只调整特征尺度，不在 token 之间传递信息。

对于 hidden states $X\in\mathbb{R}^{B\times T\times C}$，GPT-2 的 LayerNorm 沿最后一个维度 $C$ 做 normalization。也就是说，每个 batch 中的每个 token 都独立计算自己的均值和方差：

$$
\mu_{b,t}=\frac{1}{C}\sum_{c=1}^{C}X_{b,t,c},
\qquad
\sigma^2_{b,t}=\frac{1}{C}\sum_{c=1}^{C}(X_{b,t,c}-\mu_{b,t})^2
$$

它不会跨 batch 维度 $B$ 统计，也不会把不同 token 的序列维度 $T$ 混在一起。归一化后，再使用可训练的缩放参数 $\gamma\in\mathbb{R}^C$ 和偏移参数 $\beta\in\mathbb{R}^C$ 调整结果。

- 输入和输出都是 $[B,T,C]$；
- 不会混合不同 token；
- 让 Attention 和 MLP 接收到的数值尺度更可控；
- GPT-2 在子层之前执行 LayerNorm，因此称为 **Pre-Norm**；原始 Transformer 图中 LayerNorm 位于相加之后，因此属于 **Post-Norm**。

Pre-Norm 还让 residual stream 保留一条不经过子层变换的直接路径。相关理论分析表明，这种排列在初始化时通常具有更容易控制的梯度，因而更利于深层 Transformer 的稳定优化。[On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)

##### 4.2 Causal Masked Multi-Head Self-Attention

> **论文**：[Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf)  
> **代码与讲解**：[OpenAI GPT-2 Attention](https://github.com/openai/gpt-2/blob/master/src/model.py) · [nanoGPT `CausalSelfAttention`](https://github.com/karpathy/nanoGPT/blob/master/model.py) · [Hung-yi Lee：Transformer](https://www.youtube.com/watch?v=ugWDIIOHtPA)

在进入 GPT-2 的计算细节前，先看 Attention 的来源。2014 年的 Bahdanau Attention 用在 RNN Encoder-Decoder 机器翻译中：Decoder 每生成一个词，就对源句不同位置计算权重，从而避免把整句信息压进单个固定长度向量。[Bahdanau 等人的论文](https://arxiv.org/abs/1409.0473)把这种机制称为对齐与翻译的联合学习。2017 年的 Transformer 进一步用 Self-Attention 作为主序列计算模块，不再依赖循环网络逐步传递状态。

Attention 让当前位置从其他可见位置读取信息。GPT-2 首先把 LayerNorm 输出投影成 Q、K、V：

$$
[Q,K,V]=XW_{qkv}
\in\mathbb{R}^{B\times T\times3C}
$$

nanoGPT 使用一个融合线性层 `c_attn` 完成这次投影，再把 Q、K、V 拆成 $h$ 个 heads：

$$
[B,T,C]\rightarrow[B,h,T,d_h],
\qquad d_h=C/h
$$

- **Query**：当前位置正在寻找什么信息；
- **Key**：每个历史位置提供什么匹配线索；
- **Value**：匹配成功后真正被汇总的信息。

下图先只跟踪一个位置：每个 token 都产生自己的 Q、K、V；当前 Query 与所有可见 Key 比较，Softmax 得到权重，再用这些权重汇总对应的 Value。GPT-2 对所有位置、所有 heads 并行执行同样的过程。

![Self-Attention 从 Q、K、V 到加权输出](diagrams/self-attention-qkv-intuition.svg)

一个 head 内的匹配分数为：

$$
S=\frac{QK^T}{\sqrt{d_h}}
$$

GPT 从左向右预测，位置 $t$ 不能读取未来 token。Causal Mask 将未来位置的分数设为负无穷：

$$
A=\mathrm{softmax}(S+M)
$$

Softmax 让每个 Query 对所有可见 Key 的权重之和为 1。随后使用权重对 Value 加权：

$$
Y=AV
$$

各个 head 的输出从 $[B,h,T,d_h]$ 拼回 $[B,T,C]$，再经过 `c_proj` 混合不同 head 的结果。

![GPT-2 Causal Masked Multi-Head Self-Attention 的完整计算过程](diagrams/gpt-attention-step-by-step.svg)

图中的 Attention 权重只用于说明 Causal Mask 和加权过程。真实权重会随着层、head 和输入内容变化。

##### 4.3 MLP 与 FFN

> **论文**：[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf)  
> **代码**：[nanoGPT `MLP`](https://github.com/karpathy/nanoGPT/blob/master/model.py)

**MLP** 的全称是 **Multi-Layer Perceptron**。在 Transformer 文献中，这一层也经常称为 **FFN（Feed-Forward Network）** 或 **position-wise FFN**。在 GPT-2 Block 中，这几个名称通常指同一个两层前馈模块。

Attention 负责不同 token 之间的信息交换；MLP/FFN 则独立处理每个 token 的特征维度：

$$
[B,T,C]
\xrightarrow{\text{c\_fc}}[B,T,4C]
\xrightarrow{\mathrm{GELU}}[B,T,4C]
\xrightarrow{\text{c\_proj}}[B,T,C]
$$

第一层 Linear 将 $C$ 维扩展到中间维度，GELU 引入非线性，第二层 Linear 再压回 $C$ 维。Transformer 文献通常将这个中间维度写成 $d_{ff}$，其中 `ff` 表示 **feed-forward**；GPT-2 取 $d_{ff}=4C$。

直观理解是：Attention 先把上下文信息送到当前 token，MLP/FFN 再在当前 token 内重新组合、筛选和放大不同特征。所有位置共享同一组 MLP 参数，但不会在 MLP 内直接读取其他位置，因此可以并行执行。

![GPT-2 Block 中的 LayerNorm、Residual 与 MLP](diagrams/gpt-mlp-residual-norm.svg)

对于 $4C$ 中间维度，MLP 两个矩阵约有 $8C^2$ 个参数；Attention 的 Q、K、V 和输出投影约有 $4C^2$ 个参数。因此 GPT-2 Block 中相当一部分参数位于 MLP。

##### 4.4 Residual Connection 与 Residual Stream

> **论文**：[Deep Residual Learning for Image Recognition（ResNet）](https://arxiv.org/abs/1512.03385)  
> **代码**：[Kaiming He 的原始 ResNet 模型](https://github.com/kaiminghe/deep-residual-networks)

前面分别介绍了 Attention 和 MLP 的计算。GPT-2 不会直接用任一子层的输出替换输入，而是通过 Residual Connection 将子层输出加回原来的 hidden states。

Residual Connection 在 ResNet 中被系统化。ResNet 最初要解决的是 **degradation problem**：普通网络继续加深后，训练误差反而上升；这不只是测试集过拟合，因为更深模型连训练集都更难优化。[ResNet 论文](https://arxiv.org/abs/1512.03385)让堆叠层学习相对于输入的更新 $F(X)$，输出写成：

$$
Y=X+F(X)
$$

![ResNet 中的 Residual Block：主分支学习 F(x)，shortcut 直接传递 x](diagrams/resnet-residual-block.svg)

如果当前子层暂时学不到有用更新，只需让 $F(X)$ 接近 0，信息仍能沿 identity shortcut 保留下来。shortcut 也为梯度提供了更直接的传播路径，使深层网络更容易优化。

GPT-2 将同一思想用于 Attention 和 MLP。设 Block 输入为 $X$：

$$
H=X+\mathrm{CausalAttention}(\mathrm{LN}_1(X))
$$

$$
Y=H+\mathrm{MLP}(\mathrm{LN}_2(H))
$$

贯穿多个 Decoder Blocks、不断接收这些更新的数据通道称为 **Residual Stream**，也就是 hidden states 在各层之间连续传递和相加的路径。

#### 5. 重复多个 Decoder Blocks

GPT-2 将相同结构重复 $L$ 次：

$$
X_0\rightarrow X_1\rightarrow X_2
\rightarrow\cdots\rightarrow X_L
$$

每层的输入输出都是 $[B,T,C]$，但各层参数彼此独立。第 1 层和第 12 层的 `c_attn`、LayerNorm 和 MLP 都是不同的参数张量。

浅层通常更直接地处理局部、位置和词法信息，后续层可以继续组合更复杂的上下文关系。这是研究中常见的整体趋势，并不表示每层被预先指定了固定任务。

训练反向传播时，需要保存各层 hidden states、Q/K/V 和 MLP 中间结果。这也是 activation 显存会随层数、序列长度和 batch size 增长的原因。

#### 6. Final LayerNorm 与 LM Head

> **论文**：[Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) · [GPT-2 论文](https://cdn.openai.com/better-language-models/language-models.pdf)  
> **代码**：[OpenAI GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py) · [nanoGPT `lm_head`](https://github.com/karpathy/nanoGPT/blob/master/model.py)

最后一个 Decoder Block 输出 $X_L$ 后，GPT-2 先执行 Final LayerNorm，再将每个 token 的 $C$ 维向量投影到词表大小 $V$：

$$
\mathrm{logits}
=\mathrm{LMHead}(\mathrm{LN}_f(X_L))
\in\mathbb{R}^{B\times T\times V}
$$

每个位置都有 $V$ 个 logits，分别对应词表中每个 token 的未归一化分数。

GPT-2 使用 **weight tying**：输入端的 Token Embedding 和输出端的 LM Head 共享同一组矩阵参数。nanoGPT 通过让 `wte.weight` 和 `lm_head.weight` 指向同一张量实现这一点。

如果把最后位置的 hidden state $h$ 看成一个 query，把词表矩阵的第 $i$ 行 $e_i$ 看成 token $i$ 的输出向量，那么 LM Head 计算的就是：

$$
z_i=h^Te_i
$$

这与向量召回的直觉相似：模型用 $h$ 同时为所有候选 token 打分，方向和内容更匹配的 token 通常得到更高 logit。区别是 LM Head 会对**整个固定词表做一次精确的稠密矩阵乘法**；它不是在外部文档库中执行 approximate nearest neighbor search，而且通常也没有先把向量归一化成 cosine similarity。Softmax 随后才把这些 logits 转换成概率。

![LM Head 可以直观理解为对整个 token 词表做精确向量打分](diagrams/lm-head-vector-retrieval.svg)

到这里，GPT-2 的输入、Decoder Block 和输出都已经展开。下面的汇总图把完整数据流、一个 Pre-Norm Block 和 Attention 内部计算放在同一页中，适合在理解各层之后回看。

![GPT Decoder、Causal Masked Self-Attention 与自回归生成](diagrams/gpt-decoder.svg)

---

## 训练与推理

> **本章代码与文档**：[TRL](https://github.com/huggingface/trl) · [PyTorch CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [Megatron Core Vocab-Parallel Cross Entropy](https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/apidocs/core/core.tensor_parallel.cross_entropy.html) · [vLLM](https://github.com/vllm-project/vllm) · [SGLang](https://github.com/sgl-project/sglang)

GPT-2 训练和推理使用同一组网络。训练阶段通过正确答案计算 loss 并更新参数；推理阶段不再更新参数，而是反复选择下一个 token。

### 训练目标

训练时输入一整段 token，让位置 $t$ 预测位置 $t+1$。所有位置可以在一次前向计算中并行得到 logits。

LM Head 为每个位置输出 $V$ 个 logits。标准 Decoder-only LLM 预训练对完整词表计算精确的 Softmax 与 Cross Entropy：

> **Cross Entropy Loss**  
> 对位置 $t$ 的 logits $z_t$ 执行 Softmax，正确 token $y_t$ 的概率为  
> $$
> p(y_t\mid x_{\le t})=
> \frac{\exp(z_{t,y_t})}{\sum_{v=1}^{V}\exp(z_{t,v})}
> $$
> 在 $N$ 个有效预测位置上取平均后，loss 为  
> $$
> \mathcal{L}=-\frac{1}{N}\sum_t\log p(y_t\mid x_{\le t})
> $$
> 正确 next token 的预测概率越高，这一项 loss 越小。

分母中的 $\sum_{v=1}^{V}$ 覆盖整个词表。实现时通常不会先生成概率、再取对数，而是直接计算 **Log-Softmax**：

$$
\log p_v
=z_v-\operatorname{logsumexp}(z),
\qquad
\operatorname{logsumexp}(z)
=m+\log\sum_{j=1}^{V}\exp(z_j-m),
\quad m=\max_j z_j
$$

减去最大 logit $m$ 可以避免指数运算溢出。随后，**Negative Log-Likelihood（NLL，负对数似然）**只取正确类别 $y_t$ 对应的 log probability，并取负值：

$$
\ell_t=-\log p_{y_t}
$$

因此“Log-Softmax + NLL”正好等价于 Cross Entropy。PyTorch 的 [`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)将两步组合成数值稳定的实现，训练代码直接传入 logits 和右移一位的 targets，不需要手动执行 Softmax。

完整词表计算的主要成本首先来自 LM Head 的稠密矩阵乘法 $[B,T,C]\times[C,V]$，随后还要完成对 $V$ 个 logits 的归一化。现代训练通常使用 GPU 矩阵乘法、fused Cross Entropy kernel，并在大词表或大模型中把词表维度切分到多个设备；[Megatron Core 的 Vocab-Parallel Cross Entropy](https://docs.nvidia.com/megatron-core/developer-guide/0.16.0/apidocs/core/core.tensor_parallel.cross_entropy.html)仍计算精确结果，只是把 logits 和归一化过程分布到多个 GPU。

标准 LLM next-token pretraining 通常**不使用 negative sampling**。Negative sampling 通过少量负样本训练一个不同的对比目标，曾用于 [word2vec](https://arxiv.org/abs/1301.3781) 等词向量模型；它不能直接替代“对完整词表归一化”的 next-token likelihood。Sampled Softmax 等近似方法存在，但不是现代 Decoder-only LLM 预训练的常规默认方案。

### 使用 TRL 训练 GPT-2

[TRL](https://huggingface.co/docs/trl/sft_trainer) 是 Hugging Face 提供的语言模型后训练框架，包含 SFT、DPO、GRPO 等 Trainer。下面使用 `SFTTrainer` 在 TinyStories 的一小部分数据上继续训练 GPT-2：

```python
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

model_id = "openai-community/gpt2"
output_dir = "output/models/gpt2-tinystories"

train_dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train[:1%]",
)
eval_dataset = load_dataset(
    "roneneldan/TinyStories",
    split="validation[:1%]",
)

trainer = SFTTrainer(
    model=model_id,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=SFTConfig(
        output_dir=output_dir,
        dataset_text_field="text",
        max_length=512,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        num_train_epochs=1,
        eval_strategy="steps",
        eval_steps=100,
        save_steps=100,
        logging_steps=10,
        report_to="none",
    ),
)

trainer.train()
trainer.save_model()
```

为了让示例能在较小环境中运行，代码只读取少量数据。`train[:1%]` 使用 [Hugging Face Datasets 的 split slicing 语法](https://huggingface.co/docs/datasets/v1.10.0/splits.html)，表示训练集开头的 1%；`validation[:1%]` 同理表示验证集开头的 1%。

`SFTTrainer` 会完成 tokenizer、batch 组织、labels 构造、反向传播和 checkpoint 保存。模型内部仍然执行“当前位置预测下一个 token”的交叉熵训练。这里展示的是训练接口和数据流；完整的 GPT-2 预训练还需要更大的数据集、更多训练步数和分布式计算资源。

### 自回归推理

推理时只读取最后位置的 logits：

$$
z=\mathrm{logits}[:, -1, :]
$$

经过 temperature 调整和 Softmax 后得到词表分布，再使用 greedy、top-k 或随机采样选出一个 token。新 token 追加到输入末尾，继续下一轮前向计算。

![GPT-2 训练与生成如何使用 logits](diagrams/gpt-next-token-loop.svg)

Softmax 只负责把 logits 转成分布，最终选择哪个 token 还取决于解码策略。vLLM 和 SGLang 会负责模型加载、请求调度、KV Cache 管理和高性能解码，但不会改变这套基本生成过程。

这两个推理框架可以运行多种 Decoder-only 模型。下面选用体积较小、带 chat template 的 Qwen2.5 Instruct 展示对话接口；模型虽然不再是 GPT-2，但底层仍沿用前面介绍的自回归生成流程。

#### 使用 vLLM 推理

下面使用 vLLM 的离线 `LLM` 接口进行批量对话推理。`llm.chat` 会根据模型 tokenizer 中的 chat template，把结构化消息转换成模型实际读取的 token 序列：

```python
from vllm import LLM, SamplingParams

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
messages_list = [
    [{"role": "user", "content": "用一句话解释什么是 KV Cache。"}],
    [{"role": "user", "content": "为什么 GPT 需要 Causal Mask？"}],
]

llm = LLM(model=model_id)
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    max_tokens=128,
)

outputs = llm.chat(messages_list, sampling_params)
for output in outputs:
    print(output.outputs[0].text)
```

`LLM` 适合离线批量推理；需要在线服务时，vLLM 还可以启动 OpenAI-compatible API Server。接口和服务方式参见 [vLLM Quickstart](https://docs.vllm.ai/en/latest/getting_started/quickstart/)。

#### 使用 SGLang 推理

SGLang 的离线 `Engine` 接口接收普通文本 prompt。对于 Instruct 模型，应先使用 tokenizer 应用对应的 chat template：

```python
from transformers import AutoTokenizer
import sglang as sgl

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
messages_list = [
    [{"role": "user", "content": "用一句话解释什么是 KV Cache。"}],
    [{"role": "user", "content": "为什么 GPT 需要 Causal Mask？"}],
]

tokenizer = AutoTokenizer.from_pretrained(model_id)
prompts = [
    tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    for messages in messages_list
]

engine = sgl.Engine(model_path=model_id)
outputs = engine.generate(
    prompts,
    {
        "temperature": 0.7,
        "top_p": 0.9,
        "max_new_tokens": 128,
    },
)

for output in outputs:
    print(output["text"])

engine.shutdown()
```

`Engine.generate` 会把多个 prompt 交给同一个推理引擎统一调度；`shutdown` 用于释放引擎占用的进程和显存。更多同步、异步和流式写法参见 [SGLang Offline Engine API](https://docs.sglang.io/docs/basic_usage/offline_engine_api)与 [Sampling Parameters](https://docs.sglang.io/docs/basic_usage/sampling_params)。

### KV Cache：为什么生成时要缓存 K 和 V

> **本节论文**：[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) · [MQA](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245)  
> **本节代码**：[vLLM](https://github.com/vllm-project/vllm) · [SGLang](https://github.com/sgl-project/sglang)

训练可以一次并行处理完整序列；自回归生成则每次只增加一个 token。如果不保存历史 K、V，生成第 $t$ 个 token 时就要为前面 $t-1$ 个位置重新执行每一层的 K、V 投影。

KV Cache 将每层已经计算出的历史 Key 和 Value 保留下来：

1. **Prefill**：一次处理完整 prompt，在每层生成全部 prompt token 的 K、V；
2. **Decode**：新 token 只计算自己的 $q_t$、$k_t$、$v_t$；
3. $q_t$ 读取 Cache 中的历史 K、V，$k_t$ 和 $v_t$ 追加到 Cache；
4. 下一轮继续复用，直到请求结束。

![Prefill、逐 token Decode 与 KV Cache 显存](diagrams/kv-cache-decoding.svg)

#### KV Cache 为什么只保存 K 和 V

历史 Query 只在计算对应位置的输出时使用一次。生成新 token 时，需要的是新 Query 与历史 Key 的匹配，以及用这些权重汇总历史 Value；过去的 Query 不会再次参与计算。

第 $l$ 层的标准 KV Cache 形状通常为：

$$
K_l,V_l\in
\mathbb{R}^{B\times n_{kv}\times S\times d_h}
$$

每层投影参数不同，所以每一层都要保存自己的 K、V，不能只在模型入口保存一份。

#### KV Cache 显存

对于直接缓存 K、V 的 MHA、GQA 或 MQA：

$$
M_{KV}
=2\times B\times S\times L
\times n_{kv}\times d_h\times b
$$

$2$ 表示 Key 和 Value；$S$ 是缓存长度；$L$ 是层数；$n_{kv}$ 是 KV head 数；$b$ 是每个元素的字节数。

例如 $B=1$、$S=32768$、$L=32$、$n_{kv}=8$、$d_h=128$，使用 BF16：

$$
M_{KV}=4\ \mathrm{GiB}
$$

如果其他配置不变而使用 32 个 KV heads，Cache 会变为 16 GiB。

#### KV Cache 与常见优化

- **FlashAttention** 优化 Attention 计算的中间读写，不会消除历史 K、V；
- **KV Cache 量化**用 FP8、INT8 等格式降低每个元素的字节数；
- **Paged Attention** 分页管理不同请求的 Cache，主要减少碎片和预留浪费；
- **Sliding Window rolling cache** 只保留最近 $W$ 个 token，使 Cache 大小保持有界；
- **GQA、MQA 和 MLA** 从 Attention 结构上减少需要保存的 K、V 信息。

推理引擎由此只需长期保留各层历史位置的 K 和 V。Attention 权重会在每一步根据新 Query 重新计算，训练阶段用于反向传播的其他 activation 也不属于 KV Cache。

### 参数量与 FLOPs

> **计算参考**：[JAX Scaling Book：Transformer FLOPs](https://jax-ml.github.io/scaling-book/transformers/) · [Megatron-LM](https://github.com/NVIDIA/Megatron-LM) 

KV Cache 描述了生成阶段需要保留的数据；模型参数量还可以用来估算计算量。FLOPs 表示模型完成多少次浮点运算。对于参数全部参与计算的 Dense Transformer，可以用参数量 $P$ 快速估算：

| 阶段 | 近似计算量 |
|---|---:|
| 前向传播 / 推理 | **$2P$ FLOPs/token** |
| 训练：前向传播 + 反向传播 | **$6P$ FLOPs/token** |
| 训练 $N$ 个 token | **$6PN$ FLOPs** |

`2P` 来自前向传播中的乘法和加法；训练还需要计算 activation gradient 和 weight gradient，因此约为前向传播的 3 倍。

这些公式是数量级估算，主要覆盖模型权重对应的矩阵乘法。使用 MoE 时，$P$ 应取每个 token 实际激活的参数量，而不是全部专家参数量；上下文很长或使用 activation checkpointing 时，实际计算量会更高。数值精度会改变硬件吞吐和运行时间，但不会改变同一组运算的 FLOPs 数量。

逐层计算方法见 [JAX Scaling Book 的 Transformer FLOPs 章节](https://jax-ml.github.io/scaling-book/transformers/)。

---

## 从 GPT-2 到现代开源大模型

> **本章论文**：[Bahdanau Attention](https://arxiv.org/abs/1409.0473) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [MQA](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245) · [MLA / DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [Linear Transformer](https://arxiv.org/abs/2006.16236)  
> **本章代码与模型资料**：[nanoGPT Attention](https://github.com/karpathy/nanoGPT/blob/master/model.py) · [Mistral Inference](https://github.com/mistralai/mistral-inference) · [DeepSeek](https://github.com/deepseek-ai) · [Qwen](https://github.com/QwenLM) · [GLM](https://github.com/zai-org)

GPT-2 提供了一个结构清晰的 Decoder-only 参照。现代开源大模型仍然使用“token 表示 → 多层 Decoder → LM Head”的总体流程，但会更换 Attention 形式，引入 MoE 或新的 Residual 设计，也可能加入视觉输入。本章先比较 Attention 的常见变化，再看 DeepSeek V4、Qwen3.5 和 GLM-5.2 如何组合这些组件。

### Attention 的常见变化

前文使用 GPT-2 的 MHA 和 Full Causal Attention 解释了基本计算过程，也说明了 KV Cache 的来源。现代模型中的 Attention 主要从两个相互独立的方面变化：

1. K、V 是否在 Query heads 之间共享；
2. 每个 Query 可以读取哪些历史位置。

> **本节参考**：[MHA](https://arxiv.org/abs/1706.03762) · [MQA](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245) · [MLA](https://arxiv.org/abs/2405.04434) · [Mistral 7B](https://arxiv.org/abs/2310.06825)

#### MHA、GQA、MQA 与 MLA

设 Query head 数为 $n_q$，KV head 数为 $n_{kv}$：

| 结构 | Query heads | KV heads | 核心变化 | KV Cache |
|---|---:|---:|---|---|
| MHA | $h$ | $h$ | 每个 Query head 有自己的 K、V | 最大 |
| GQA | $h$ | $g$，$1<g<h$ | 一组 Query heads 共享一组 K、V | 约为 MHA 的 $g/h$ |
| MQA | $h$ | $1$ | 所有 Query heads 共享一组 K、V | 约为 MHA 的 $1/h$ |
| MLA | 多个 | 不直接按 KV heads 缓存 | 缓存压缩后的 latent 表示 | 由 latent 维度决定 |

![MHA、GQA、MQA 与 MLA 的结构和 KV Cache 对比](diagrams/attention-head-sharing.svg)

**MHA** 是 GPT-2 使用的标准结构，表达直接，但 KV Cache 最大。

**MQA** 保留多个 Query heads，让所有 Query heads 共享同一组 K、V，主要用于降低增量解码时的 Cache 读取和显存带宽需求。[MQA 论文](https://arxiv.org/abs/1911.02150)

**GQA** 位于 MHA 和 MQA 之间。例如 32 个 Query heads 可以分成 8 组，每组共享一个 KV head。它是质量和推理效率之间的常见折中。[GQA 论文](https://arxiv.org/abs/2305.13245)

**MLA** 将 K、V 相关信息压缩进更小的 latent 表示，需要时再通过投影参与 Attention。它的 Cache 不能直接用 KV head 数衡量。[DeepSeek-V2 技术报告](https://arxiv.org/abs/2405.04434)

#### Full、Sliding Window、Sparse 与 Linear Attention

![Full、Sliding Window、Sparse 与 Linear Attention](diagrams/attention-patterns.svg)

- **Full Causal Attention**：位置 $t$ 读取 $0\sim t$ 的全部 token，计算量随长度平方增长；
- **Sliding Window Attention**：只读取最近 $W$ 个 token，将复杂度降到 $O(TW)$；
- **Sparse 或 Indexed Attention**：只选择少量历史位置或 token blocks，选择方式可以固定，也可以由索引器学习；
- **Linear Attention**：通过核映射或递归状态避免显式形成 $T\times T$ 矩阵，计算形式不再等同于精确 Full Softmax Attention。[Linear Transformer 论文](https://arxiv.org/abs/2006.16236)

这两类变化可以组合使用。例如 Mistral 7B 同时使用 GQA 和 Sliding Window Attention。[Mistral 7B 论文](https://arxiv.org/abs/2310.06825)

### DeepSeek V4

> **模型资料**：[DeepSeek V4 官方说明](https://api-docs.deepseek.com/news/news260424/) · [DeepSeek V4 技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/DeepSeek_V4.pdf) · [mHC 论文](https://arxiv.org/abs/2512.24880)  
> **代码**：[Transformers DeepSeek V4 实现](https://github.com/huggingface/transformers/tree/main/src/transformers/models/deepseek_v4)

DeepSeek V4 是 Decoder-only MoE。它组合局部滑窗、压缩稀疏 Attention 和强压缩 Attention，并使用 mHC 在多条残差流之间进行受约束的混合。前部 MoE 层使用固定哈希路由，后部 MoE 层切换为学习得到的路由。

**mHC（Manifold-Constrained Hyper-Connections）**把普通 Transformer 中的一条 residual stream 扩展为 $m$ 条并行 streams。每个 Attention 或 MoE 子层只接收这些 streams 的一个加权组合，子层输出再按另一组权重写回各条 streams；与此同时，$H_{res}$ 保留并混合原有信息：

$$
X_{l+1}=H_{res}X_l+H_{post}^{T}F(H_{pre}X_l)
$$

$H_{pre}$ 决定子层读取哪些 stream，$H_{post}$ 决定计算结果写回哪些 stream，$H_{res}$ 则维持稳定的 residual 信息通路。mHC 的约束让这些 mixing weights 保持良好的数值性质，目标是在增加表示能力的同时避免深层网络中的信号放大和训练不稳定。完整约束见 [mHC 论文](https://arxiv.org/abs/2512.24880)。

![DeepSeek V4 模型结构](diagrams/deepseek-v4-architecture.svg)

V4 的 Hybrid Attention 按层使用 Local、CSA 和 HCA。CSA 会先压缩长序列表示，再由轻量 indexer 为当前 Query 选择少量 Top-k 历史条目，核心 Attention 只计算这些候选。下面是 DeepSeek 技术报告中 DSA 的原始结构图；绿色路径展示 indexer 与 Top-k selector，V4 的 CSA 在压缩后的序列上沿用这类稀疏选择思路。

![DeepSeek 技术报告中的 DSA 稀疏 Attention 原始结构图](diagrams/deepseek-dsa-original.png)

V4-Flash 与 V4-Pro 使用同类架构，但宽度、深度和专家数量不同。官方发布的 V4-Flash 为 284B 总参数、13B 激活参数，V4-Pro 为 1.6T 总参数、49B 激活参数，均支持 1M context。参见 [DeepSeek V4 官方说明](https://api-docs.deepseek.com/news/news260424/)和 [DeepSeek V4 模型文档](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)。

### Qwen3.5

> **模型资料**：[Qwen3.5 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-9B) · [Transformers Qwen3.5 实现](https://github.com/huggingface/transformers/tree/main/src/transformers/models/qwen3_5)

Qwen3.5 是原生多模态模型家族。视觉编码器先把图像或视频转换成视觉 token，再与文本 token 交错送入语言模型。语言模型每四层形成一个循环：前三层使用 Gated DeltaNet 线性 Attention，第四层使用 Gated Full Attention。

![Qwen3.5 模型结构](diagrams/qwen35-architecture.svg)

Qwen3.5 家族同时提供 Dense 和 Sparse MoE checkpoints：Dense 版本的 FFN 全量参与计算，MoE 版本则只激活部分专家。阅读具体模型时，需要结合 checkpoint 配置判断它采用哪一种 FFN。参见 [Qwen3.5 模型文档](https://huggingface.co/docs/transformers/model_doc/qwen3_5)和 [Qwen3.5 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-9B)。

### GLM-5.2

> **模型资料**：[GLM-5.2 官方模型卡](https://huggingface.co/zai-org/GLM-5.2-FP8) · [GLM-5.2 官方说明](https://huggingface.co/blog/zai-org/glm-52-blog)  
> **代码**：[Transformers GLM MoE DSA 实现](https://github.com/huggingface/transformers/tree/main/src/transformers/models/glm_moe_dsa)

GLM-5.2 是 Decoder-only MoE，并使用 DeepSeek Sparse Attention。IndexShare 让每四个稀疏 Attention 层共享一次 Top-k 索引结果，减少重复执行索引器的计算。

![GLM-5.2 模型结构](diagrams/glm52-architecture.svg)

图中的蓝色总线表示“一次索引、四层复用”：Shared Indexer 生成一组 Top-k 历史位置，四个 DSA 层复用这些候选位置，同时保留各自的 Q/K/V 投影、Attention 权重和层参数。

训练中的 MTP 辅助层还可以预测多个后续 draft token，部署时用于 speculative decoding。MTP 是附加的多 token 预测模块，不在普通的逐 token 生成路径中，因此在图中单独画成侧支。参见 [GLM-5.2 官方模型卡](https://huggingface.co/zai-org/GLM-5.2-FP8)、[GLM MoE DSA 文档](https://huggingface.co/docs/transformers/main/model_doc/glm_moe_dsa)和 [GLM-5.2 官方说明](https://huggingface.co/blog/zai-org/glm-52-blog)。


---

## 附录：重要名词解释

| 名词 | 直观解释 |
|---|---|
| token | tokenizer 切分文本后得到的基本单位，可能是字、词或词的一部分。 |
| token ID | token 在词表中的整数编号，编号本身没有连续数值含义。 |
| tokenizer | 把文本转换为 token IDs，并能将 token IDs 转回文本的规则和程序。 |
| embedding table | 形状为 $[V,C]$ 的可学习参数表，每一行保存一个 token 的向量。 |
| embedding | 使用 token ID 从 embedding table 中查出的向量。 |
| hidden states | GPT 各层之间传递的主要 token 表示，通常为 $[B,T,C]$。 |
| activation | 前向计算产生的中间张量，包括 hidden states、Q/K/V 和 MLP 中间结果。 |
| logits | LM Head 输出的未归一化分数，通常为 $[B,T,V]$。 |
| probability | 对 logits 使用 Softmax 后得到的概率分布。 |
| Causal Masked Self-Attention | 每个位置只读取当前位置及其左侧 token 的 Self-Attention。 |
| LM Head | 将 hidden size $C$ 投影到词表大小 $V$，得到 logits。 |
| KV Cache | 推理时保存每层历史 token 的 K、V，供后续 token 复用。 |

三组相关概念的关系：

1. **Embedding 与 hidden states**：Embedding 是查表得到的 token 向量；加入位置信息后成为初始 hidden states。
2. **Hidden states 与 activations**：hidden states 是 activation 的一种；activation 还包括 Q/K/V、Attention 输出和 MLP 中间结果。
3. **Logits 与 probability**：logits 是模型直接输出的分数；经过 Softmax 后才是概率。
