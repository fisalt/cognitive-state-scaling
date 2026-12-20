# Cognitive State Scaling

**A new scaling-law program for growing intelligence through persistent cognitive states.**

[中文说明](README_zh.md) · [Architecture](docs/architecture.md) · [Scaling protocol](docs/scaling_protocol.md) · [Roadmap](ROADMAP.md)

> [!IMPORTANT]
> This repository is an early research preview. It contains small, auditable PyTorch
> reference implementations—not the final fused kernels or a production memory system.
> Claims from unpublished manuscripts are hypotheses to test, not repository guarantees.

## A new scaling law for growing intelligence

The prevailing scaling recipe enlarges parameters **P**, training data **D**, and context
length **C**. It still treats almost every inference episode as a fresh start. A capable
model can reconstruct a temporary working memory inside its context, yet that state is
discarded, expensive to replay, and difficult to transfer.

**Cognitive State Scaling (CSS)** proposes a new scaling law: besides scaling model size,
data, and context, intelligence must scale the amount of *effective experience state* that
can be formed, retained, selectively retrieved, and updated. We regard this as one of the
necessary conditions for genuinely growing intelligence. A system that cannot preserve and
reuse its own experience may become a stronger pretrained expert, but it remains an amnesic
expert rather than an intelligence that continues to develop.

The simplest loss surface is

$$
\mathcal{L}=F(P,D,C,S_{\mathrm{eff}}),
$$

where $S_{\mathrm{eff}}$ is the effective capacity of persistent, retrievable, and
updatable cognitive state. The aim is not merely a longer prompt. It is an architecture
that can compress experience, retrieve a small relevant part, carry it between episodes,
and consolidate it under explicit controls.

A more operational form separates physical state from useful state and active computation:

$$
\mathcal L = F(P,D,C,S_{raw},S_{eff},K_{active},U_{rate},G_{consolidate}).
$$

The research program asks whether families of models exhibit a reproducible state-scaling
term, for example

$$
\mathcal L \approx \mathcal L_\infty + aP^{-\alpha}+bD^{-\beta}+cC^{-\gamma}
+dS_{eff}^{-\delta}+\text{interaction terms},
$$

and whether accumulated state changes the *future learning curve*, rather than merely the
current answer. CSS is therefore presented as a falsifiable scaling-law hypothesis and an
engineering program, not yet as a universally established empirical law.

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

The strongest CSS hypothesis is a learning-to-learn law: useful experience should reduce
the new data and optimization needed to master a related task,
$\partial N_q(S)/\partial S_{\mathrm{eff}} < 0$.

### Why it may be necessary

Scaling $P$ expands what can be internalized during training; scaling $D$ expands prior
experience; scaling $C$ expands temporary working context. None alone gives a model a
bounded-cost, persistent, editable memory of what happens *after deployment*. Persistent
state is needed to support cumulative experience, personal or domain adaptation, long-lived
skills, causal credit across episodes, and learning-to-learn without replaying the entire
history. CSS does not claim that memory alone is sufficient for intelligence; it claims that
scalable state is one necessary substrate for intelligence that genuinely grows.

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
| **MVA** | How can fixed-size linear memory retain more of a Softmax model? | High-order QK integration combines complementary frequency channels; recursive vocabulary residuals make equivalent capacity grow multiplicatively while approximation error can decay across levels | Capacity expansion and Softmax inheritance |
| **GPA** | Can an unboundedly growing Softmax KV cache have a bounded-state equivalent? | Finite-precision deduplication and counting establish a finite upper bound; position/content separation, inter-layer similarity, multi-level decomposition, and enhanced readout compress toward a practical fixed state | Theoretical foundation for near-unbounded effective memory |
| **RSA** | How can a very large equivalent state be read precisely without activating all of it? | Coarse-to-fine deep-shallow residual memory and recursive sparse routing; shallow relevance selects deeper details | Sparse, noise-robust retrieval |
| **OEM** | How does temporary recurrent state become accumulated experience? | Trainable initial recurrent states receive gradients across training sequences and act as explicit model memory | Persistent experience and consolidation |
| **MST** | How can Softmax's filtering behavior be retained with near-linear long-context cost? | Multi-scale compression keeps routed regions at high resolution and compresses irrelevant regions progressively | Evidence routing and external-memory access |
| **CRG-NTK** | How can the model reach memories at positions beyond its training window? | Cyclic, randomly truncated, dynamically growing positional augmentation plus relevance routing | Positional generalization and the context/state interface |

MVA is published at ICML 2025: [paper and citation](https://proceedings.mlr.press/v267/ning25b.html).
The length-extension work is available through
[TMLR](https://www.jmlr.org/tmlr/papers/) and
[OpenReview](https://openreview.net/forum?id=b29TPa8NPT). GPA, RSA, OEM, and MST are
active research manuscripts; their interfaces and empirical claims may change.

## GPA: why bounded state can represent an apparently unbounded cache

GPA provides the central theoretical bridge from context scaling to state scaling. With
$b$-bit values and key/value widths $d_k,d_v$, the number of distinct representable KV pairs
is finite:

$$
C \leq 2^{b(d_k+d_v)}.
$$

For exact duplicate pairs, retaining each distinct pair once together with its occurrence
count preserves the Softmax attention result exactly. Thus even an arbitrarily long token
sequence does not imply an unbounded number of *distinct finite-precision KV types*. In this
formal sense, Softmax attention can be viewed as a bounded-state linear model with an
astronomically large upper bound.

The key contribution is not to allocate that impossible flat bound. GPA explains how to
compress toward a practical state whose single-level size is on the order of a head width,
then recover much larger equivalent capacity through token-type bounds, position/content
separation, cross-layer redundancy, multi-level residual composition, and stronger readout.
As hierarchy depth approaches the feature/head dimension, the number of distinguishable
compositions can approach the finite-precision upper bound of the original growing cache.
We call this **near-unbounded effective memory**: fixed tensor shape and fixed per-token state
cost, but an enormous combinatorial space of representable histories.

This statement has important boundaries. Finite hardware never stores literal infinite
information; counts also require precision, approximate matching introduces quantization
error, and practical fixed-size states can collide or forget. The CSS program turns these
boundaries into measurable scaling variables rather than hiding them behind the word
“infinite.” GPA supplies the capacity argument; MVA, RSA, and OEM supply practical capacity,
readout, and persistence mechanisms needed for cognitive and experiential transitions.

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

### Preliminary CSS system design

```mermaid
flowchart TB
    X[events, interaction, documents, feedback] --> F[state formation: GPA]
    F --> M[capacity expansion: MVA / multi-level residual states]
    M --> R[sparse readout: RSA / MST]
    R --> W[working cognition and action]
    W --> U[online state update]
    U --> M
    M --> O[persistent prior state: OEM]
    O --> F
    M --> T[HBM -> DRAM -> SSD -> distributed state tiers]
    T --> R
    M --> K[slow consolidation]
    K --> P[model parameters]
```

The initial design has three timescales:

- **Fast working cognition:** token/chunk updates and sparse retrieval inside one episode.
- **Persistent experience:** state snapshots survive context boundaries and become the prior
  state of later episodes.
- **Slow consolidation:** stable patterns are distilled into parameters; evidence and
  provenance remain separately addressable.

Its state API must eventually support `create`, `update`, `snapshot`, `fork`, `merge`,
`transfer`, `consolidate`, and `forget`. The memory hierarchy should move hot state through
HBM, CPU memory, SSD, and distributed storage while keeping active compute bounded by
$K_{active}$ rather than total accumulated experience.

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

### Position-indexed FP8 KV memory

The [reference implementation](experimental/position_kv_memory/README.md) binds each
post-RoPE key and value to a 16- or 32-byte position. It includes exact membership
tests, ordered reconstruction, three streaming readouts and
[per-head results](experimental/position_kv_memory/EXPERIMENTS.md) for a 1M-token
Qwen3-4B trace. The encoded association consumes a finite byte budget. Each full
read scans the occupied pages. The same snapshot is available in
[the standalone repository](https://github.com/fisalt/position-kv-memory).

### Full Qwen/Triton research snapshot

The repository now also includes the complete source snapshot used in the preceding Qwen3
and Qwen3.5 experiments under
[`experimental/qwen_multilevel`](experimental/qwen_multilevel/README.md):

- two-stage and multi-level DeltaNet/Gated DeltaNet attention modules;
- transpose-aware GDN, direct-slot projection, residual propagation, learned prefix state,
  and 4/8/16-level fused bridge kernels;
- the locally modified FLA Python/Triton source tree required by those operators;
- Qwen3/Qwen3.5 model replacements, training entry points, DeepSpeed configurations, LoRA
  extraction/merge, Hugging Face `auto_map`, generation-cache, and lm-eval tooling;
- correctness, gradient, checkpointing, integration, performance, and smoke tests;
- historical development variants retained for research traceability.

This experimental snapshot is substantially less polished than the semantic reference API.
It preserves the actual research lineage and working scripts while excluding model weights,
datasets, checkpoints, caches, and evaluation outputs. Use its manifest and README to select
the current canonical path instead of treating every archived script as recommended.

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

## Expected destination

The project aims to build models that:

1. retain useful experience across otherwise independent contexts;
2. increase memory capacity without linearly increasing active compute or KV-cache length;
3. retrieve precise evidence from a huge state while suppressing irrelevant memory;
4. learn related tasks faster as useful state accumulates;
5. transfer or fork experience between agents without copying all model parameters;
6. consolidate durable knowledge while preserving provenance, deletion, and forgetting;
7. expose a reproducible scaling surface linking loss, transfer, state capacity, active
   state, update budget, and systems cost.

## Next plan

1. **Semantic baselines:** stabilize MVA/GPA/RSA/OEM reference equations and streaming tests.
2. **Kernel release:** audit and publish transpose-aware scalar/vector GDN plus fused
   4/8/16-level Triton paths, compared with PyTorch oracles and Gated DeltaNet.
3. **Model integration:** release Qwen3/Qwen3.5 replacement modules, checkpoint conversion,
   generation-cache, continued-pretraining, and lm-eval recipes.
4. **State scaling experiments:** sweep levels, slots, precision, active top-k, duration,
   experience count, and consolidation interval at matched compute.
5. **Growing-intelligence evaluation:** measure tokens-to-criterion, forward/backward
   transfer, retention, interference, source attribution, and selective forgetting.
6. **Tiered runtime:** implement state snapshot/fork/merge/transfer and HBM/DRAM/SSD tiering.
7. **Scaling-law validation:** fit and challenge the proposed CSS laws across model sizes,
   domains, and experience sequences; publish negative results and regime boundaries.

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
