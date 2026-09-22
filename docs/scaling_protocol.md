# Cognitive-state scaling protocol

The central goal is to measure effective state, not reward a larger allocation by definition.

## Proposed law

Cognitive State Scaling treats persistent effective state as a new scaling axis:

$$
\mathcal L \approx \mathcal L_\infty+aP^{-\alpha}+bD^{-\beta}+cC^{-\gamma}
+dS_{eff}^{-\delta}+\text{interactions}.
$$

This form is a hypothesis to fit and falsify. The stronger growing-intelligence prediction is
that useful accumulated state shifts future learning curves:
$\partial N_q(S)/\partial S_{eff}<0$, where $N_q$ is the new experience required to reach a
fixed quality on task $q$. A state that only lowers current loss but does not improve future
learning is useful memory, but not yet evidence for the full CSS claim.

## Controlled axes

Sweep one axis at a time before fitting joint laws:

- parameters $P$;
- training tokens $D$;
- working context $C$;
- raw state capacity $S_{raw}$ (levels × slots × width);
- active retrieved state $K_{active}$;
- online update rate and consolidation interval;
- number and diversity of prior experiences.

Keep tokenizer, data order, optimizer budget, precision, and hardware fixed within a sweep.
Report both matched-compute and matched-quality views.

## Required measurements

### Quality

- language-model loss and standard capability suites;
- exact and semantic retrieval over delay and distractor count;
- continual-learning transfer and backward transfer;
- tokens/steps to criterion on a new but related task;
- calibrated forgetting after explicit deletion.

### State behavior

- occupied/effective rank and routing entropy;
- slot collision and rewrite frequency;
- contribution by level and read channel;
- retention half-life;
- state sensitivity: output change under state ablation, shuffle, and corruption.

### Systems

- bytes in HBM/DRAM/SSD;
- active bytes read and written per token;
- kernel time, HBM bandwidth, and end-to-end tokens/s;
- prefill and decode latency separately;
- state snapshot, restore, transfer, and merge cost.

## Minimal experiment matrix

1. Zero state vs learned state vs carried runtime state.
2. One level vs 2/4/8/16 levels at matched raw bytes.
3. Dense read vs top-k/hierarchical read at matched state.
4. State capacity sweeps with fixed $P,D,C$.
5. Experience-count sweeps measuring tokens-to-criterion on held-out tasks.
6. State reset, unrelated-state, and source-deletion controls.

Fit power-law or broken-power-law relationships only after publishing residual plots and
confidence intervals. A lower loss caused solely by more active FLOPs is not evidence of a
state scaling law.
