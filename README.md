# Cognitive State Scaling

**Scaling intelligence through persistent cognitive states.**

[中文说明](README_zh.md) · [Architecture](docs/architecture.md) · [Scaling protocol](docs/scaling_protocol.md) · [Roadmap](ROADMAP.md)

> [!IMPORTANT]
> This repository is an early research preview. It contains small, auditable PyTorch
> reference implementations—not the final fused kernels or a production memory system.
> Claims from unpublished manuscripts are hypotheses to test, not repository guarantees.

## Why state should become a scaling axis

The prevailing scaling recipe enlarges parameters **P**, training data **D**, and context
length **C**. It still treats almost every inference episode as a fresh start. A capable
model can reconstruct a temporary working memory inside its context, yet that state is
discarded, expensive to replay, and difficult to transfer.

**Cognitive State Scaling (CSS)** studies a fourth resource:

$$
\mathcal{L}=F(P,D,C,S_{\mathrm{eff}}),
$$

where $S_{\mathrm{eff}}$ is the effective capacity of persistent, retrievable, and
updatable cognitive state. The aim is not merely a longer prompt. It is an architecture
that can compress experience, retrieve a small relevant part, carry it between episodes,
and consolidate it under explicit controls.

We represent intelligence at step $t$ as

$$
I_t=(\theta_t,S_t,C_t), \qquad
y_t=f_{\theta_t}\!\left(x_t,C_t,R(S_t,q_t)\right), \qquad
S_{t+1}=U(S_t,e_t).
$$

- $\theta_t$: slowly changing implicit knowledge in model parameters.
- $S_t$: explicit persistent neural/evidence state.
- $C_t$: transient working context.
- $R$: sparse, query-dependent retrieval.
- $U$: online state update; a slower process may consolidate state back into $\theta$.

The strongest CSS hypothesis is a learning-to-learn law: useful state should reduce the
new experience needed to master a related task,
$\partial N_q(S)/\partial S_{\mathrm{eff}} < 0$.

## Research lineage

```mermaid
flowchart LR
    A[Long history] --> B[Bounded state compression]
    B --> C[MVA<br/>multi-level capacity]
    C --> D[GPA<br/>principled KV approximation]
    D --> E[RSA<br/>hierarchical sparse retrieval]
    E --> F[OEM<br/>persistent learned memory]
    F --> G[Cognitive State Scaling<br/>state formation, transfer, consolidation]
    A --> H[CRG-NTK / MST<br/>long-context position and routing]
    H --> E
```

The project unifies a sequence of ideas:

| Component | Question | Mechanism | Role in CSS |
|---|---|---|---|
| **MVA** | How can fixed-size linear memory retain more of a Softmax model? | High-order QK integration and recursive multi-level vocabulary residuals | Capacity expansion |
| **GPA** | What makes KV-cache compression principled? | Deduplication, position/content separation, positional compression, cross-layer reuse, multi-level readout | State formation |
| **RSA** | How can a large state be read without activating all of it? | Deep–shallow residual memory and recursive sparse routing | Sparse retrieval |
| **OEM** | How does temporary recurrent state become experience? | Learnable initial states optimized across sequences | Persistent memory |
| **CRG-NTK / MST** | How do we preserve position and route long histories? | Position-scale augmentation and hierarchical token routing | Context/state interface |

MVA is published at ICML 2025: [paper and citation](https://proceedings.mlr.press/v267/ning25b.html).
The length-extension work is available through
[TMLR](https://www.jmlr.org/tmlr/papers/) and
[OpenReview](https://openreview.net/forum?id=b29TPa8NPT). GPA, RSA, OEM, and MST are
active research manuscripts; their interfaces and empirical claims may change.

## The core architecture

CSS separates **storage capacity** from **active compute**.

1. **Compress.** An online update maps a stream into bounded recurrent states.
2. **Decompose.** Deeper levels store the residual not explained by shallower levels.
3. **Route.** A coarse state predicts which fine state dimensions or regions matter.
4. **Read.** Multiple channels combine selective nonlinear retrieval with a direct query path.
5. **Persist.** Learnable initial states encode prior experience; runtime states can be reset,
   detached, forked, merged, serialized, and eventually moved across storage tiers.
6. **Consolidate.** A slower learner converts stable state into model parameters while
   preserving provenance and forgetting controls.

The RSA reference operator implements the current two-stage formulation at each level:

$$
\begin{aligned}
s_l &= C_l k_l,\\
r_l &= \operatorname{GDN}(q,k_l,s_l;H_l^{in}),\\
q_l^{out} &= \operatorname{Softmax}(r_l)W_{rs,l}+\frac{q}{16}W_{qs,l},\\
o_l &= \operatorname{GDN}(q_l^{out},s_l,v_l;H_l^{out}).
\end{aligned}
$$

Here $H_l^{in}\in\mathbb{R}^{d\times m}$ and
$H_l^{out}\in\mathbb{R}^{m\times d}$. Keeping these layouts explicit prevents a gate
from accidentally acting on the feature axis after transposition. Deeper levels receive
the reconstruction residual of the preceding level.

## What is implemented

The package uses one public layout, `[batch, time, heads, width]`, and returns explicit
state objects from every forward pass.

- `MVA`: bounded multi-level slot memory with residual vocabulary decomposition and
  complementary Softmax/sigmoid read channels.
- `GPA`: normalized assignment, position/content separation, residual hierarchy,
  cross-level gating, and direct plus nonlinear readout.
- `RecursiveSparseAttention`: two-stage multi-level gated delta recurrence with
  non-square inner/outer states and the standalone query branch.
- `OEM`: RSA with trainable initial states and scaled memory gradients.
- Tests for output shape, finite gradients, OEM memory gradients, and full-sequence versus
  token-streaming equivalence.

The references intentionally use Python recurrence so every state transition is visible.
They define correctness targets for Triton kernels; they are not speed benchmarks.

## Quick start

```bash
git clone https://github.com/fisalt/cognitive-state-scaling.git
cd cognitive-state-scaling
python -m pip install -e ".[dev]"
pytest
python examples/minimal.py
```

Minimal usage:

```python
import torch
from cognitive_state_scaling import OEM

q, k, v = (torch.randn(2, 128, 8, 64) for _ in range(3))
memory = OEM(dim=64, heads=8, levels=4, slots=64)

output, state = memory(q, k, v)       # starts from learned experience
next_output, state = memory(q, k, v, state=state.detach())  # continues the stream
```

## State scaling is more than state size

A larger raw tensor is not automatically better memory. Experiments should report at least:

- raw state bytes and effective occupied capacity;
- active state read/write FLOPs and HBM traffic per token;
- retrieval selectivity and collision/interference rate;
- retention as a function of delay, distractors, and update count;
- transfer gain and tokens-to-criterion on related tasks;
- forgetting, contamination, provenance, and deletion behavior;
- wall-clock throughput at matched quality and matched memory budget.

The initial experimental surface is

$$
(P,D,C,S_{raw},S_{eff},K_{active},U_{rate}),
$$

where $K_{active}$ is the retrieved subset and $U_{rate}$ is the state update budget. See
[`docs/scaling_protocol.md`](docs/scaling_protocol.md) for proposed controlled sweeps.

## What this project is not

- **Not just long context:** replaying more tokens is different from carrying a compressed,
  editable state between episodes.
- **Not just RAG:** external documents are evidence; cognitive state also contains learned
  latent procedures, summaries, and routing structure.
- **Not ordinary agent memory:** the state participates directly in differentiable sequence
  computation and can be trained end to end.
- **Not a claim that fixed state is lossless:** compression, interference, and update stability
  are central measurements, not assumptions to hide.

## Reproducibility and project policy

- No checkpoints, datasets, private manuscripts, credentials, or machine-specific paths are
  committed.
- Published results must identify the exact operator revision, state budget, active budget,
  data mixture, seed count, and baseline configuration.
- New optimized kernels must include a PyTorch oracle test, forward/backward error bounds,
  adversarial shape tests, and a matched-hardware benchmark.
- Security-sensitive state operations—export, merge, deletion, and consolidation—must retain
  provenance metadata in the future runtime.

## Status

| Area | Status |
|---|---|
| Auditable PyTorch MVA/GPA/RSA/OEM | Initial reference |
| Streaming state API | Initial reference |
| Qwen replacement modules | Experimental, being cleaned for release |
| Triton 4/8/16-level fused kernels | Experimental, validation pending |
| Hierarchical CPU/SSD state store | Planned |
| State fork/merge/transfer | Planned |
| Consolidation and scaling-law suite | Planned |

Contributions are welcome after reading [CONTRIBUTING.md](CONTRIBUTING.md). Research priorities
and release gates are tracked in [ROADMAP.md](ROADMAP.md).

## Citation

For the published MVA method, use the official PMLR citation. For this evolving repository:

```bibtex
@software{wang2026cognitivestatescaling,
  title  = {Cognitive State Scaling},
  author = {Wang, Ning},
  year   = {2026},
  url    = {https://github.com/fisalt/cognitive-state-scaling}
}
```

## License and acknowledgements

Released under Apache-2.0. The optimized research prototypes build on ideas and infrastructure
from the open-source [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention)
ecosystem; derived releases must preserve their upstream notices. See [NOTICE](NOTICE).
