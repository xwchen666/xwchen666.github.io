# 机器学习科普：基础知识

## 目录

- [科普希望达到的目的](#科普希望达到的目的)
- [最简单的 MLP 网络](#最简单的-mlp-网络)
  - [单层 MLP](#单层-mlp)
  - [两层 MLP](#两层-mlp)
  - [FLOPs 的作用与限制](#flops-的作用与限制)
- [如何训练](#如何训练)
  - [梯度下降：根据梯度更新参数](#梯度下降根据梯度更新参数)
  - [BP 的基本原理](#bp-的基本原理)
  - [两层 MLP 的梯度计算](#两层-mlp-的梯度计算)
- [参数如何更新：SGD 与 Adam](#参数如何更新sgd-与-adam)
  - [SGD](#sgd)
  - [Adam 优化器](#adam-优化器)
- [延伸阅读](#延伸阅读)
- [附录：重要名词解释](#附录重要名词解释)
  - [张量与形状](#张量与形状)
  - [模型训练](#模型训练)
  - [最容易混淆的概念](#最容易混淆的概念)

---

## 科普希望达到的目的

- 根据张量形状估算神经网络的参数量和理论 FLOPs。
- 理解前向计算、反向传播、梯度下降和优化器。

---

## 最简单的 MLP 网络

统一使用 $A\in\mathbb{R}^{m\times n}$ 表示“$A$ 是一个 $m$ 行、$n$ 列的矩阵”。示意图中直接标记为 $m\times n$

### 单层 MLP

![使用 batch 输入的单层 MLP](diagrams/single-layer-mlp.svg)

设输入、权重和标签分别为：

$$
X\in\mathbb{R}^{B\times6},\qquad
W\in\mathbb{R}^{6\times1},\qquad
Y\in\mathbb{R}^{B\times1}
$$
单层 MLP计算过程如下：
$$
z=XW,\qquad \hat Y=\operatorname{sigmoid}(z)
$$

$$
L=\frac{1}{B}\sum_{i=1}^{B}(Y_i-\hat Y_i)^2
$$


这段计算分成三步：

1. $XW$：同一份权重处理 batch 中的所有样本，每个样本得到一个分数 $z_i$；
2. Sigmoid：把分数变成 $0\sim1$ 的概率；
3. Loss：逐样本比较预测和标签，再对 batch 求平均。理论上这个 Loss 越小，就表示神经网络的预估越准。

这里输出维度为 1，是因为这个例子做二分类：线性层输出 1 个 logit，再经过 Sigmoid 得到正类概率。二分类也可以输出 2 个 logits，再用 Softmax 表示两个类别的概率。

MLP 的输出维度由任务决定：

- **单标签 $C$ 类分类**：最后一层通常输出 $C$ 个 logits。训练时常用的交叉熵损失直接接收 logits，内部完成 Log-Softmax；推理时可以用 Softmax 得到各类别概率，再选择概率最大的类别。因为 Softmax 不改变 logits 的大小顺序，直接对 logits 取 `argmax` 会得到相同类别。
- **多标签分类**：通常也输出 $C$ 个 logits，但每个类别独立使用 Sigmoid，不使用要求类别互斥的 Softmax。
- **回归**：若要预测 $K$ 个连续值，通常输出 $K$ 维。

更一般地，若：

$$
X\in\mathbb{R}^{B\times d_{in}},\qquad
W\in\mathbb{R}^{d_{in}\times d_{out}}
$$

那么：

$$
Z=XW+b\in\mathbb{R}^{B\times d_{out}}
$$

偏置 (Bias) $b\in\mathbb{R}^{d_{out}}$ 会广播到 batch 中的每一行；前面的具体二分类例子为简化表达，没有写偏置。

因为输出矩阵 $Z$ 中每一个元素计算需要 $d_{in}$ 次乘法和 $d_{in}$ 次加法，那么矩阵乘法 FLOPs 公式可以表示如下：

$$
F_{\mathrm{GEMM}}\approx2B\,d_{in}d_{out}
$$

一般网络的 FLOPs 只统计 GEMM，激活函数和 loss 因为计算量比较小，在计算 FLOPs 时忽略。


另外一个单层 MLP 的参数由参数矩阵 $W$ 决定，参数量如下：

$$
P_{\mathrm{linear}}=d_{in}d_{out}+d_{out}
$$


### 两层 MLP

![两层 MLP 的矩阵流与 hidden states](diagrams/two-layer-mlp.svg)

设：

$$
X\in\mathbb{R}^{B\times6},\quad
W_1\in\mathbb{R}^{6\times4},\quad
W_2\in\mathbb{R}^{4\times1}
$$

$$
Z_1=XW_1,\qquad H=\operatorname{sigmoid}(Z_1)
$$

$$
Z_2=HW_2,\qquad \hat Y=\operatorname{sigmoid}(Z_2)
$$

对应形状：

$$
X:\ B\times6
\rightarrow Z_1,H:\ B\times4
\rightarrow Z_2,\hat Y:\ B\times1
$$

- $Z_1$：第一层激活前的值；
- $H$：第一层激活后的 hidden states；
- $Z_2$：第二层激活前的 logits；
- $\hat Y$：第二次 Sigmoid 后的预测。

Hidden states 是模型学到的中间表示。这里每个样本从 6 维原始特征变成 4 维隐藏特征。

#### 理论推理 FLOPs

完整前向包括两次矩阵乘法、两次 Sigmoid 和 loss。为了快速估算主要计算量，通常只统计占绝大部分计算的矩阵乘法：

$$
F_{\mathrm{GEMM}}
\approx2B(6\times4+4\times1)=56B
$$

当 $B=3$ 时：

$$
F_{\mathrm{GEMM}}=168\ \mathrm{FLOPs}
$$

所以当 $B=3$ 时，常说该网络的前向计算约为 168 FLOPs。这个数字是矩阵乘法部分的近似值；Sigmoid 和 loss 确实也需要计算，只是相较矩阵乘法通常很小，因此在快速估算中省略。

### FLOPs 的作用与限制

FLOPs 描述“一次前向或反向需要完成多少浮点运算”。它主要用来回答下面几个问题：

1. **比较计算规模**：输入长度、batch 或 hidden size 改变后，计算量会增加多少；
2. **比较算法**：两个实现得到相同结果时，哪一个理论计算量更小；
3. **估算计算时间下限**：如果算子需要 $F$ FLOPs，GPU 在相应精度下的峰值吞吐是 $C$ FLOP/s，那么仅考虑计算时：

$$
T_{\mathrm{compute}}\gtrsim\frac{F}{C}
$$

4. **估算训练成本**：把单步 FLOPs 乘以训练步数，可以得到一次训练的大致总计算量；
5. **辅助判断性能瓶颈**：再结合算子需要从 HBM 读写的 bytes，可以判断它更可能受计算吞吐还是显存带宽限制。

需要区分两个容易混淆的单位：

- **FLOPs**：一次计算包含多少次浮点运算，是工作量；
- **FLOP/s、TFLOP/s**：硬件每秒能完成多少浮点运算，是计算速度。$1\ \mathrm{TFLOP/s}=10^{12}\ \mathrm{FLOP/s}$。

FLOPs 不能直接等同于运行时间。即使两个算子的 FLOPs 一样，矩阵形状、数据类型、HBM 读写量、缓存复用、kernel launch、Tensor Core 利用率和算子融合方式不同，实际速度仍可能相差很大。

如何把 FLOPs 与 GPU TFLOP/s、HBM 带宽结合起来判断 compute-bound 或 memory-bound，见[访存：从算术强度判断瓶颈](04-机器学习科普-访存.md#如何判断一个算子是-compute-bound-还是-memory-bound)。

---

## 如何训练

训练的目标是让 loss 逐步变小。每次迭代都重复下面四步：

1. 前向计算预测和 loss；
2. 反向传播得到梯度；
3. 优化器更新参数；
4. 清空梯度，处理下一个 batch。

![一次训练迭代的闭环](diagrams/training-loop.svg)

### 梯度下降：根据梯度更新参数

先把网络中的某个参数记为 $\theta$，loss 记为 $L(\theta)$。梯度：

$$
\frac{\partial L}{\partial\theta}
$$

表示参数 $\theta$ 增大一点时，loss 会朝哪个方向、以多快的速度变化。为了让 loss 下降，参数沿梯度的反方向更新：

$$
\theta_{\mathrm{new}}
=\theta_{\mathrm{old}}-\eta\frac{\partial L}{\partial\theta}
$$

其中 $\eta$ 是学习率：太大会让更新跨过合适的位置，太小则训练很慢。对矩阵参数 $W$，同样对矩阵中的每个元素应用这个更新。

梯度下降说明了“拿到梯度以后怎么改参数”。接下来的问题是：多层网络中的参数隔着很多层，怎样算出它对最终 loss 的梯度？

### BP 的基本原理

将网络写成连续函数：

$$
x_0\xrightarrow{f_0}x_1\xrightarrow{f_1}x_2\rightarrow\cdots
\xrightarrow{f_{n-1}}x_n\rightarrow L(x_n,y)
$$

其中 $x_i$ 是第 $i$ 层的输入，$\theta_i$ 是这一层的参数。单个操作可写作：

$$
x_{i+1}=f_i(x_i,\theta_i)
$$

对所有样本，训练的目标是找到一组参数 $\theta$，使损失最小。由链式法则：

$$
\frac{\partial L}{\partial \theta_i}
=\frac{\partial L}{\partial x_{i+1}}
\frac{\partial x_{i+1}}{\partial \theta_i}
=\frac{\partial L}{\partial x_{i+1}}
\frac{\partial f_i}{\partial \theta_i}
$$

这个公式只有两部分：

- $\frac{\partial L}{\partial x_{i+1}}$：后一层传回来的梯度；
- $\frac{\partial f_i}{\partial\theta_i}$：当前层对自身参数的局部导数。

两者相乘，就得到当前层参数对最终 loss 的梯度。反向传播的方向与前向相反：先从 loss 得到靠近输出端的梯度，再逐层向输入端传播。

下面把这套过程应用到一个具体的两层 MLP。

### 两层 MLP 的梯度计算

对这个网络，梯度计算严格分成两步：

1. 先求每个算子自己的局部导数；
2. 再用“上游梯度 × 局部导数”，把梯度从 loss 一层层传回去。

仍使用前面的两层 MLP：

$$
Z_1=XW_1,\qquad H=\operatorname{sigmoid}(Z_1)
$$

$$
Z_2=HW_2,\qquad \hat Y=\operatorname{sigmoid}(Z_2)
$$

$$
L=\frac{1}{B}\sum_{i=1}^{B}(Y_i-\hat Y_i)^2
$$

#### 第一步：只求每个算子的局部导数

Loss 对预测的导数：

$$
\frac{\partial L}{\partial\hat Y}
=\frac{2}{B}(\hat Y-Y)
$$

Sigmoid 的局部导数：

$$
\frac{\partial\hat Y}{\partial Z_2}
=\hat Y\odot(1-\hat Y)
$$

$$
\frac{\partial H}{\partial Z_1}
=H\odot(1-H)
$$

线性层 $Z=AW$ 的局部关系来自：

$$
dZ=dA\,W+A\,dW
$$

因此，当该层收到上游梯度 $G_Z$ 时：

$$
G_A=G_ZW^T,\qquad G_W=A^TG_Z
$$

这里统一记：

$$
G_A\equiv\frac{\partial L}{\partial A}
$$

#### 第二步：把上游梯度乘上局部导数

从 loss 开始：

$$
G_{\hat Y}=\frac{2}{B}(\hat Y-Y)
$$

经过第二个 Sigmoid：

$$
G_{Z_2}
=G_{\hat Y}\odot\hat Y\odot(1-\hat Y)
$$

经过第二个线性层 $Z_2=HW_2$：

$$
G_{W_2}=H^TG_{Z_2},
\qquad
G_H=G_{Z_2}W_2^T
$$

经过第一个 Sigmoid：

$$
G_{Z_1}=G_H\odot H\odot(1-H)
$$

经过第一个线性层 $Z_1=XW_1$：

$$
G_{W_1}=X^TG_{Z_1},
\qquad
G_X=G_{Z_1}W_1^T
$$

形状检查：

| 梯度 | 形状 |
|---|---|
| $G_{\hat Y},G_{Z_2}$ | $B\times1$ |
| $G_{W_2}$ | $4\times1$ |
| $G_H,G_{Z_1}$ | $B\times4$ |
| $G_{W_1}$ | $6\times4$ |

![两层 MLP 的链式法则与梯度流](diagrams/backprop-chain-rule.svg)

得到权重梯度后，再用梯度下降更新两层参数：

$$
W_1\leftarrow W_1-\eta G_{W_1},\qquad
W_2\leftarrow W_2-\eta G_{W_2}
$$

每个线性层的反向阶段通常有两次主要矩阵乘法：一次计算权重梯度，一次计算传给前一层的梯度。因此只看矩阵乘法时，**前向 + 反向计算量粗略估为纯前向的约 3 倍**。

---

## 参数如何更新：SGD 与 Adam

“如何训练”已经说明了梯度下降的基本更新方向。本节只比较优化器拿到当前梯度 $g_t$ 后，具体怎样生成参数更新量，以及需要额外保存什么。

### SGD

不带 momentum 的 SGD 直接使用当前 batch 的梯度 $g_t$，就是前面介绍的基本梯度下降更新。它不需要为每个参数保存历史状态，因此额外显存较少。

如果使用 momentum SGD，则需要为每个参数额外保存一份动量状态。

### Adam 优化器

Adam 为每个参数维护一阶矩 $m$ 和二阶矩 $v$：

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t
$$

$$
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2
$$

更新时使用经过偏差修正的 $\hat m_t,\hat v_t$：

$$
\theta_{t+1}
=\theta_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
$$

Adam 会综合历史梯度及其平方，而不是只看当前的 $g_t$。但 $m$、$v$ 与参数形状相同，并且常以 FP32 保存，因此优化器状态占用的显存明显高于不带 momentum 的 SGD。

---

## 延伸阅读

1. [显存计算与数值精度](02-机器学习科普-显存计算.md)
2. [GPT 网络结构](03-机器学习科普-GPT网络结构.md)
3. [访存](04-机器学习科普-访存.md)
4. [分布式计算](05-机器学习科普-分布式计算.md)

---

## 附录：重要名词解释

### 张量与形状

| 名词 | 直观解释 |
|---|---|
| 标量（scalar） | 单个数，例如 loss 值。 |
| 向量（vector） | 一列或一行数，例如一个样本的特征。 |
| 矩阵（matrix） | 二维数表，例如线性层权重 $W[d_{in},d_{out}]$。 |
| 张量（tensor） | 对标量、向量、矩阵以及更高维数组的统称。 |
| shape | 张量每个维度的大小。例如 $X[B,T,C]$ 表示 batch 大小为 $B$、序列长度为 $T$、每个 token 的特征维度为 $C$。 |
| batch（$B$） | 一次并行送入模型的一组样本。 |
| sequence length（$T$） | 每个样本包含的 token 数量。 |
| hidden size（$C$ 或 $d$） | 模型为每个 token 保存的特征数量。 |
| vocabulary size（$V$） | 词表中可用 token 的总数。 |

### 模型训练

| 名词 | 直观解释 |
|---|---|
| 参数（parameter） | 模型通过训练学习的数值，例如权重 $W$ 和偏置 $b$。 |
| 前向传播（forward） | 输入依次经过各层，最终得到预测和 loss 的过程。 |
| loss | 衡量预测与正确答案差距的标量；训练的目标是减小它。 |
| 梯度（gradient） | loss 对某个变量的偏导数，表示该变量改变时 loss 会如何变化。 |
| 反向传播（backward / BP） | 从 loss 出发，按链式法则从后向前计算各参数梯度。 |
| 优化器（optimizer） | 根据梯度更新参数的算法，例如 SGD、Adam。 |
| learning rate | 每次参数更新的步长，通常记为 $\eta$。 |
| step / iteration | 完成一次前向、反向和参数更新。 |
| epoch | 训练数据集被完整使用一遍。 |
| optimizer state | 优化器额外保存的状态。例如 Adam 为每个参数保存 $m$ 和 $v$。它不是模型参数，但训练时需要占用显存。 |

### 最容易混淆的概念

**参数、梯度与 optimizer state**：参数是模型学习的数值；梯度说明参数应该如何改变；optimizer state 是优化器为了决定更新幅度而保存的历史信息。
