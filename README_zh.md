# Cognitive State Scaling：认知状态扩展

**通过持久认知状态扩展智能。**

本项目试图把“状态容量”建立为参数量、训练数据和上下文长度之外的第四条 scaling
轴。模型不应在每次会话开始时重新成为“失忆专家”，而应能把经历压缩为固定成本的
状态，只激活与当前问题相关的小部分，并在新任务中继续更新、迁移和巩固。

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

我们关注的 scaling surface 是

$$\mathcal L=F(P,D,C,S_{\mathrm{eff}}),$$

并希望检验“越有经验，学习相关新任务所需样本越少”的关系：
$\partial N_q(S)/\partial S_{\mathrm{eff}}<0$。

## MVA → GPA → RSA → OEM

| 方法 | 主要问题 | 在成长智能中的作用 |
|---|---|---|
| MVA | 固定状态怎样获得更大的等效容量？ | 多级残差词表与多通道读取 |
| GPA | Softmax KV Cache 应怎样被有原则地压缩？ | 去冗余、位置解耦、多级状态形成 |
| RSA | 大容量状态怎样避免全量读取？ | 深浅层状态、递归稀疏路由 |
| OEM | 状态怎样从临时缓存变成训练经验？ | 可学习初始状态与跨序列巩固 |

这条路线把“长历史 → 状态压缩 → 容量扩展 → 稀疏读取 → 持久更新”连成一体。
MVA 已发表于 ICML 2025（[论文页面](https://proceedings.mlr.press/v267/ning25b.html)）；
GPA、RSA、OEM、MST 仍是持续演进的研究手稿。

## 当前代码

仓库提供统一 `[B,T,H,D]` 接口和显式状态返回值：

- `MVA`：多级槽状态、残差分解、Softmax/Sigmoid 双通道读取；
- `GPA`：归一化写入、内容/位置状态分离、跨级读取；
- `RecursiveSparseAttention`：非方形状态的两阶段多级 GDN/RSA；
- `OEM`：带可学习前置记忆的 RSA；
- 测试：梯度有限性、OEM 初始状态梯度、整段与逐 token 流式等价性。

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
