# Cognitive State Scaling：认知状态扩展

**一种面向成长智能的全新 Scaling Law：通过持久认知状态扩展智能。**

本项目提出 **Cognitive State Scaling Law（认知状态扩展定律，CSS）**：除参数量
$P$、训练数据 $D$ 和上下文长度 $C$ 外，智能还应随“可形成、可保持、可稀疏读取、
可持续更新的有效经历状态”$S_{eff}$ 扩展。我们认为这是实现真正成长智能的必要条件
之一。一个系统如果无法保留并复用自身经历，可以成为越来越强的预训练专家，却仍然
是每次会话重新开始的“失忆专家”，而不是能够持续成长的智能体。

> 当前仓库是研究初版：代码强调公式可读性、流式一致性和梯度可验证性，不代表最终
> Triton 性能实现；未发表手稿中的结论均应视为待验证假设。

## 核心定义

$$
I_t=(\theta_t,S_t,C_t),\qquad
y_t=f_{\theta_t}(x_t,C_t,R(S_t,q_t)),\qquad
S_{t+1}=U(S_t,e_t).
$$

- $\theta_t$：参数中的慢速隐式知识；
- $S_t$：可持久、可检索、可更新的显式神经状态与证据状态；
- $C_t$：当前工作上下文；
- $R$：由查询驱动的稀疏读取；
- $U$：在线状态更新，后续可由更慢的过程把稳定经验巩固回参数。

最简 scaling surface 是

$$\mathcal L=F(P,D,C,S_{\mathrm{eff}}),$$

并希望检验“越有经验，学习相关新任务所需样本越少”的关系：
$\partial N_q(S)/\partial S_{\mathrm{eff}}<0$。

更完整的实验对象是

$$
\mathcal L=F(P,D,C,S_{raw},S_{eff},K_{active},U_{rate},G_{consolidate}),
$$

其中 $K_{active}$ 是一次读取实际激活的状态，$U_{rate}$ 是在线更新预算。CSS 的关键
判据不只是当前任务 loss 随状态变大而下降，还包括：积累经历后，相关新任务达到同等
能力所需的数据和优化步数是否持续下降。当前它是一项可证伪的新 scaling-law 假说和
系统研究计划，而不是已经被宣称为无条件成立的普适定律。

参数扩展提高训练期间可内化的知识，数据扩展增加先验经历，上下文扩展增加一次会话的
临时工作记忆；三者都没有自动提供部署后以固定成本持久保存、编辑和迁移经历的能力。
因此，可扩展认知状态不是智能的充分条件，却可能是实现长期成长、跨任务迁移、个体化
和学习如何学习的必要底座之一。

## MVA → GPA → RSA → OEM

| 方法 | 主要问题 | 在成长智能中的作用 |
|---|---|---|
| MVA | 固定状态怎样获得更大的等效容量？ | 高阶 QK 多频段整合、多级残差词表带来乘法式容量增长和逐级误差衰减 |
| GPA | 无限增长 KV Cache 是否存在固定状态等效形式？ | 有限精度去重计数给出上界，再通过位置解耦、层间相似、多级状态和增强读取逼近实用固定状态 |
| RSA | 近乎无限的等效容量怎样被精确读取？ | 深浅层残差状态和由浅入深的递归稀疏路由，只激活相关记忆 |
| OEM | 临时状态怎样成为可积累的经历？ | 可学习初始状态通过跨序列梯度更新成为模型的显式前置记忆 |
| MST | 外部历史怎样以近线性代价读取？ | 保留相关区域的细粒度表示，逐级压缩无关区域 |
| CRG-NTK | 怎样访问训练窗口之外的位置？ | 动态位置尺度增强和路由读取，建立长上下文与持久状态的接口 |

这条路线把“长历史 → 状态压缩 → 容量扩展 → 稀疏读取 → 持久更新”连成一体。
MVA 已发表于 ICML 2025（[论文页面](https://proceedings.mlr.press/v267/ning25b.html)）；
GPA、RSA、OEM、MST 仍是持续演进的研究手稿。

## GPA：固定状态为何可能等效于无限增长的 KV Cache

GPA 是从 Context Scaling 走向 Cognitive State Scaling 的核心理论桥梁。若 K/V 的
数值精度为 $b$ bit，维度分别为 $d_k,d_v$，那么可表示的不同 K/V 对数量存在有限上界：

$$C\le 2^{b(d_k+d_v)}.$$

对于完全相同的 K/V，只保存一份向量及出现次数，可以无损重建 Softmax Attention。
因此，序列长度可以无限增长，但在有限精度下“不同 K/V 类型”的集合并不会无限增长；
从这一意义上，Softmax Attention 可以被理解为一个状态上界极其巨大、但有限的线性
状态模型。

GPA 最重要的贡献不是直接分配这个不可实现的平坦上界，而是说明如何把它逐步压缩到
实用固定状态：单级状态大小可以控制在 head dimension 的量级，再利用 token 类型上界、
位置与内容解耦、层间冗余、多级残差组合以及增强读取，使多个固定小状态获得极大的组合
等效容量。当层级深度接近 head dimension 时，组合状态可逼近原始增长 KV Cache 在有限
精度下的容量上界。也就是说，我们追求的是：**固定张量形状、固定单 token 状态成本，
但接近无穷的有效记忆容量。**

这里的“接近无穷”是有限精度条件下的等效容量，而不是声称有限硬件能保存字面意义上的
无限信息。计数精度、近似聚类、状态冲突、遗忘和读取误差都必须被实验测量。GPA 给出容量
与等效性的理论起点，MVA 负责把容量变成可训练的多级结构，RSA 负责精准稀疏读取，OEM
负责把状态变成可继承的经历；这些能力共同构成认知与经历跃迁的基础。

## CSS 初步系统设计与目标

初步系统包含三个时间尺度：

1. **快速工作认知**：在 token/chunk 内更新状态并稀疏读取；
2. **持久经历状态**：状态跨越上下文边界，成为之后任务的起始记忆；
3. **慢速知识巩固**：把稳定模式蒸馏回参数，同时保留外部证据和来源。

状态生命周期最终应支持
`create → update → snapshot → fork → merge → transfer → consolidate → forget`；
存储层级覆盖 HBM、CPU DRAM、SSD 和分布式存储，计算量由一次激活的 $K_{active}$ 决定，
而不是由全部累积经历决定。

期望实现的模型应能：

- 在独立上下文之间保留有效经历；
- 在不线性增加活跃计算和 KV Cache 的前提下扩展等效记忆；
- 从巨大状态中读取精确证据并抑制无关记忆；
- 随经历积累更快学会相关任务；
- 在智能体间迁移或分叉经历，而不复制全部模型参数；
- 可审计地进行巩固、来源追踪和选择性遗忘。

## 下一步计划

1. 固化 MVA/GPA/RSA/OEM 参考公式、状态布局和流式一致性测试；
2. 公开并审计转置 gate、vector gate 和 4/8/16 级融合 Triton 算子；
3. 整理 Qwen3/Qwen3.5 集成、持续训练、权重合并、生成缓存和 lm-eval 流程；
4. 在匹配计算量下扫描层数、slot、精度、top-k、经历数量和巩固周期；
5. 建立 tokens-to-criterion、迁移、保持、干扰、来源和遗忘评测；
6. 实现状态快照、分叉、合并、迁移以及 HBM/DRAM/SSD 分级运行时；
7. 跨模型规模和任务验证 CSS 定律，并公开失效区间与负结果。

## 当前代码

仓库提供统一 `[B,T,H,D]` 接口和显式状态返回值：

- `MVA`：多级槽状态、残差分解、Softmax/Sigmoid 双通道读取；
- `GPA`：归一化写入、内容/位置状态分离、跨级读取；
- `RecursiveSparseAttention`：非方形状态的两阶段多级 GDN/RSA；
- `OEM`：带可学习前置记忆的 RSA；
- 测试：梯度有限性、OEM 初始状态梯度、整段与逐 token 流式等价性。

### 位置索引与多级 FP8 KV 联合记忆

[参考实现](experimental/position_kv_memory/README_zh.md) 将 RoPE 后的 K、V 与 16 或 32 字节的位置索引绑定到同一路径，提供有序恢复、路径计数和三种流式读出。位置与内容的关联信息计入固定字节预算，每次完整读取仍需扫描所有已写入的页面。参见 [Qwen3-4B 连续 1M 实验](experimental/position_kv_memory/EXPERIMENTS.md) 和 [独立仓库](https://github.com/fisalt/position-kv-memory)。

### 完整 Qwen/Triton 实验源码

此前在 `/home/wangning/rsa2_qwen3` 中实际使用的研究代码已经按源码快照公开到
[`experimental/qwen_multilevel`](experimental/qwen_multilevel/README.md)，包括：

- 两阶段、多级 DeltaNet/Gated DeltaNet 注意力；
- transpose-aware GDN、direct slot、残差传播、可学习前置状态和 4/8/16 级融合算子；
- 上述算子依赖的本地修改版 FLA Python/Triton 源码；
- Qwen3/Qwen3.5 模型替换、训练入口和 DeepSpeed 配置；
- LoRA 参数提取与完整权重合并、Hugging Face `auto_map`、KV/状态缓存和 lm-eval；
- 正确性、梯度、checkpoint、融合、效率、smoke 与长上下文测试脚本；
- 为便于追溯保留的历史开发版本。

快照不包含基础模型、数据、checkpoint、评测输出、缓存或凭据。该目录保留了真实研究
过程，因此同时存在推荐入口与历史脚本；请先阅读目录内 README 和源码清单。

```bash
git clone https://github.com/fisalt/cognitive-state-scaling.git
cd cognitive-state-scaling
python -m pip install -e ".[dev]"
pytest
python examples/minimal.py
```

详细架构、实验协议和发布计划分别见
[架构说明](docs/architecture.md)、[Scaling 实验协议](docs/scaling_protocol.md)与
[路线图](ROADMAP.md)。

## 研究原则

1. 状态变大不等于有效记忆变大，必须测量冲突、遗忘和有效占用。
2. 稀疏读取必须同时报告准确率、激活比例、HBM 流量与端到端吞吐。
3. 任一 Triton 算子都必须有 PyTorch oracle、前反向误差测试和极端形状测试。
4. 参数、状态、上下文和外部证据必须分开计量。
5. 状态导出、合并、删除和巩固最终都要保留来源与审计信息。

本仓库不会提交模型权重、训练数据、私有手稿、访问凭据或机器路径。许可证为
Apache-2.0。
