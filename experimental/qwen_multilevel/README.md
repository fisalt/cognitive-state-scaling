# Qwen multi-level two-stage GDN research snapshot

This directory publishes the Python, Triton, training, merging, generation-cache, evaluation,
test, and benchmark code used during the Qwen3/Qwen3.5 multi-level Cognitive State Scaling
experiments. It is a source-only snapshot of `/home/wangning/rsa2_qwen3` made in September
2026. Model weights, datasets, checkpoints, caches, and result directories are deliberately
excluded.

> This is experimental research code. The root `src/cognitive_state_scaling` package is the
> readable semantic reference. This directory preserves the actual optimized implementation
> and its development history, including scripts that contain the original machine paths.

## Current architecture

The canonical gated path at level $l$ is

$$
\begin{aligned}
s_l &= C_l k_l,\\
r_l &= \operatorname{GDN}_{transpose}(q,k_l,s_l,g_l^{in},\beta_l^{in}),\\
q_l^{out} &= \operatorname{Softmax}(r_l)W_{rs,l}+\frac{q}{16}W_{qs,l},\\
o_l &= \operatorname{GDN}(q_l^{out},s_l,v_l,g_l^{out},\beta_l^{out}).
\end{aligned}
$$

The inner state is `[B,H,D,M]`; the outer state is `[B,H,M,D]`. Learned initial inner and
outer states provide OEM-style prefix memory. Deeper levels consume the residual not explained
by previous levels. The current fused bridge supports 4/8/16 levels and slot widths including
64/128/256/512.

## Source map

### Canonical attention and kernels

| File | Purpose |
|---|---|
| `multi_level_two_stage_delta_attention.py` | Current multi-level module, learned states, slot projection, controls, routing, residuals, loop/unrolled/fused dispatch |
| `chunk_gdn_transpose.py`, `chunk_gdn_transpose_v2.py` | Non-square transpose-aware scalar/vector gated delta recurrences and PyTorch references |
| `chunk_gdn_value_h.py` | Outer/value-state GDN preparation and recurrent kernels |
| `fused_hasq_bridge.py` | Softmax, route MLP, cross-route mixing, and direct-q bridge |
| `fused_hasq_bridge_multilevel.py` | Tiled 8/16-level bridge supporting large slot widths |
| `fused_two_stage_gdn.py` | Two-recurrence fused forward/backward orchestration |
| `fused_residual_slot.py` | Residual propagation and next-level slot projection |
| `fused_four_level_controls.py` | Fused beta/gate control generation |
| `chunk_o_residual.py` | Output plus key/value residual fusion |
| `chunk_dn.py`, `two_stage_delta_attention.py` | Pure DeltaNet and original two-stage baselines |
| `linear_state_attention*.py` | Original RSA/linear-state PyTorch and Triton development lineage |

### Model integration

- `modeling_qwen3_multi_level_two_stage_delta.py`: Qwen3 replacement wrapper.
- `modeling_qwen3_5_multi_level_delta.py`: Qwen3.5 hybrid-attention replacement wrapper.
- `modeling_qwen3c_cptz.py`, `modeling_qwen3_5_cptz.py`: local model definitions and cache
  compatibility used by training/evaluation.
- `fla/`: the complete locally modified FLA Python/Triton source required by the operators.

### Training

- `RLALM_train_PL_qwen_CPT3_multilevel_delta.py`: Qwen3 continued-pretraining entry point.
- `RLALM_train_PL_qwen35_multilevel_delta.py`: Qwen3.5 continued-pretraining entry point.
- `run_qwen3_last_m8_s128_32k_stage3.sh`: canonical 32K, 8-level, 128-slot, ZeRO-3 Qwen3 run.
- `run_qwen3_last_m8_s128_64k_stage3.sh`: 64K continuation template.
- `cmd_qwen35_multilevel8_slot128.sh`: Qwen3.5 hybrid-model training snapshot.
- `ds_configs/`: ZeRO-0/2/3 and offload configurations used in experiments.

The remaining `run_*.sh`, `cmd*.sh`, and earlier training modules record the progression from
RSA/ABC and pure DeltaNet through scalar/vector gated, has-q, direct-residual, fused, 8/16-level,
16K/32K/64K variants. They are included for reproducibility, not all as recommended defaults.

### Checkpoint conversion and evaluation

- `get_trainable_weights2.py`: extract trainable/adapter state from DeepSpeed checkpoints.
- `merge_qwen3_multilevel_lora.py`: merge Qwen3 LoRA plus custom attention weights.
- `prepare_qwen3_multilevel_auto_map.py`: make a merged Qwen3 checkpoint self-contained for
  `AutoModel` and `trust_remote_code=True`.
- `prepare_qwen35_multilevel_auto_map.py`: materialize a self-contained Qwen3.5 checkpoint.
- `qwen3_multilevel_eval_utils.py`: evaluation/cache helpers.
- `pa_lmeval_multilevel2.sh`, `pa_lmeval_multilevel2_32k.sh`: Qwen3 ARC/MMLU/NIAH flows.
- `pa_lmeval_multilevel_qwen35.sh`: Qwen3.5 prepare/smoke/ARC/MMLU/NIAH flow.

### Tests and benchmarks

All `test_*.py`, `smoke_*.py`, `debug_*.py`, `bench_*.py`, `benchmark_*.py`, and
`profile_*.py` files are included. Important starting points are:

```bash
bash run_gdn_correctness.sh
bash run_gdn_performance.sh
bash run_prefix_tests.sh
python test_multi_level_two_stage_delta.py
python test_fused_hasq_bridge_multilevel.py
python test_fused_two_stage_gdn.py
python test_learned_prefix_state.py --levels 8 --slots 128
python test_multilevel_8_16.py
```

## Tested software stack

The snapshot was last exercised with the versions in `requirements-tested.txt`. CUDA, the
GPU driver, FlashAttention build, Triton, PyTorch, and DeepSpeed must be mutually compatible.
The kernels were developed primarily on NVIDIA A100-class GPUs with bfloat16 tensors.

```bash
conda create -n css-qwen python=3.11 -y
conda activate css-qwen
pip install -r requirements-tested.txt
cd experimental/qwen_multilevel
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
```

The exact package versions are a reproducibility record, not a promise that binary wheels are
available on every CUDA platform. Building `flash-attn` and DeepSpeed may require a matching
CUDA toolkit and compiler.

## Porting the historical scripts

Historical shell files preserve paths from the training machine. Before running one, replace
or override at least:

- repository root (`/home/wangning/rsa2_qwen3`);
- conda initialization path and environment name;
- `MODEL_PATH`, `BASE_MODEL`, `ADAPTER`, `CHECKPOINT`, `MERGED`, `OUTPUT_DIR`, and
  `RESULT_ROOT`;
- GPU count, master port, DeepSpeed configuration, dataset source, and Hugging Face endpoint.

Prefer copying the desired command into a new local launcher and passing model/output paths as
environment variables. Do not create empty placeholder checkpoints or silently reset learned
multi-level states when resuming.

## Minimal validation order

1. Compile/import the canonical modules without loading a model.
2. Run transpose-GDN forward/backward correctness against its PyTorch oracle.
3. Run fused bridge and two-stage tests for the exact `(levels, slots, head_dim, dtype)` target.
4. Run learned-prefix gradient tests.
5. Run a one-layer Qwen smoke test.
6. Train a few steps with finite-value checks and conservative gradient clipping.
7. Only then start long continued pretraining or merge/evaluate a checkpoint.

### Snapshot publication checks

For this public snapshot, the canonical modules were compiled and imported from this directory
under the recorded `wn_rla3` stack with CUDA available. The root semantic-reference suite also
remained green (`4 passed`). `test_gdn_v2.correctness()` was launched from the copied tree and
produced finite forward/state comparisons for vector and scalar paths before the exhaustive
multi-kernel compile was stopped for publication. Note that this historical test prints relative
errors but does not define pass/fail thresholds; in particular, a relative gradient metric can
become very large when the reference gradient norm is near zero. Treat every optimized path as
experimental until it passes a thresholded oracle test for the exact target shape and dtype.

## Provenance and licensing

`SOURCE_MANIFEST.tsv` records every published file and SHA-256 digest. The local `fla/` tree is
derived from Flash Linear Attention and remains covered by its MIT license, reproduced under
`THIRD_PARTY_LICENSES/flash-linear-attention-MIT.txt`. Transformer/Qwen-derived model code is
released under the repository's Apache-2.0 license with its upstream notices retained where
present.
