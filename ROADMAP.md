# Roadmap

The end goal is not only a faster attention layer. It is an empirical and systems foundation
for a new Cognitive State Scaling Law: models should gain effective capacity and learn new
related tasks faster as persistent, selectively active experience state grows.

## 0.1 — semantic reference (this release)

- Unified state API and pure PyTorch MVA, GPA, RSA, and OEM.
- Explicit non-square two-stage state orientation.
- Streaming-equivalence and gradient tests.
- Research architecture and initial scaling protocol.

## 0.2 — optimized operators

- Publish audited scalar/vector-gate transpose GDN kernels.
- Fuse slot projection, two recurrences, query bridge, and residual propagation.
- Support 4/8/16 levels and slot widths 64/128/256/512.
- Require forward/backward comparison against the reference at every supported shape.
- Add A100/H100 benchmarks against Gated DeltaNet at matched state bytes.

## 0.3 — model integrations

- Qwen3 and Qwen3.5 attention replacement modules.
- Hugging Face `AutoModel` registration and generation-cache tests.
- LoRA extraction/merge and lm-eval recipes.
- Reproducible continued-pretraining configs at 8K/16K/32K/64K.

## 0.4 — state runtime

- Typed state snapshots with operator/version metadata.
- HBM ↔ CPU ↔ SSD tiering and asynchronous prefetch.
- Fork, merge, transfer, and selective forgetting.
- Evidence provenance and access policy hooks.

## 1.0 — scaling study

- Multi-scale parameter/data/context/state sweeps.
- Learning-to-learn and transfer curves.
- State interference, contamination, and deletion benchmarks.
- Consolidation from explicit state into model parameters.
