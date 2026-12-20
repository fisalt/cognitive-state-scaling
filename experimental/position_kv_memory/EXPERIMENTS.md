# Qwen3-4B position binding experiment

## Protocol

- The capture used eight A100 40 GB GPUs, Qwen3-4B snapshot `1cfa9a7208912126459214e8b04321603b3df60c`, and the first 1,000,000 tokens of a local pretokenized FineWeb-Edu stream. The data and weights are excluded. A different token order or snapshot can change the compression results.
- The first four layers use native RoPE with base 1,000,000, BF16 upstream states and tiled full causal FlashAttention for preceding layers. The scored K is rotated before E4M3FN conversion. V has no rotation. Each layer supplies eight KV heads with four Q heads each. We did not evaluate later layers, end-to-end PPL or task quality.
- The CPU evaluation compares the archive against these same FP8 bytes. NumPy 1.26.0, PyTorch 2.9.0+cu128, flash-attn 2.8.3.post1 and zstandard 0.25.0 were used. There is one deterministic continuous trace. Multiple budgets and layouts reuse the trace. This is a development benchmark.
- Each arena has a logical row cap of 1,048,576, page size 4,096 and base position zero. All 1M rows are checked after incremental writes, including the final one-row append after the 999,999 prefix. Path checks cover both index widths. The position bytes are part of the coded stream and count towards the budget.
- Four prefix lengths were used for numerical comparisons. The query is from the final visible token at each length. The reference computes full logits, uses PyTorch FP64 Softmax, and accumulates the value product in tiles of 32,768 rows. Errors are the maximum per-query relative L2 distance, with a norm floor of $10^{-30}$. The examples are finite.

## Results

| Index bytes | Layout | Arena MiB/head | Occupied MiB/head, min / mean / max | Exact ordered KV and positions |
| ---: | --- | ---: | --- | --- |
| 16 | byte | 196 | 184.94 / 189.29 / 192.94 | 32/32 heads |
| 32 | byte | 196 | 184.82 / 189.21 / 192.98 | 32/32 heads |
| 16 | byte | 224 | 184.94 / 189.29 / 192.94 | 32/32 heads |
| 32 | byte | 224 | 184.82 / 189.21 / 192.98 | 32/32 heads |
| 16 | bits | 224 | 165.01 / 182.03 / 204.72 | 32/32 heads |
| 32 | bits | 224 | 165.07 / 182.09 / 204.78 | 32/32 heads |

A 1M-row raw FP8 head with 128 K and 128 V coordinates uses 244.14 MiB without explicit indices. The 196 MiB arena reserves 19.72% less history storage. Compression depends on the data. A smaller mean size for bit planes did not yield a better worst head here. Ordered byte equality gives a bijection preserving the unordered multiset. Small tests additionally compare unordered counters directly, including repeated rows.

| Prefix | Maximum relative error of the zero-padded read, 196 MiB |
| ---: | ---: |
| 65,536 | 2.814e-14 |
| 500,000 | 2.442e-13 |
| 999,999 | 5.280e-13 |
| 1,000,000 | 4.033e-13 |

The slot-based read at 1M had maximum relative error 4.0325e-13. The separate matched-order control compares raw and decoded histories with the same 4,096-row online reduction and original key width. At 1M, 0 of 32,768 FP64 outputs differed bitwise across both index widths. This is conditional on arithmetic order and backend. It does not imply that different Softmax kernels produce identical floating-point bits.

## Failure and ambiguity controls

The diagonal dictionary can be generated from its shape. To test an especially tight budget, the entire arena was limited to the byte size of the hypothetical dense dictionary, $256L^2$. The standalone dictionary was not allocated in the benchmark. Complete pages accepted per head ranged from 86,016 to 90,112 rows at 18.0625 MiB (16 bytes), and from 94,208 to 98,304 rows at 20.25 MiB (32 bytes). These are prefix measurements for this codec. They are not universal capacity bounds.

For every head and width, the limits test found two real rows sharing the final V byte. Swapping their position suffixes preserved all adjacent pair counts but failed exact membership twice. Separately 576 deliberately mismatched associations were rejected in the 196 MiB sweep. Only aggregate diagnostics and row numbers are distributed.

## Reproduce

To verify the published tables without the model, run `python experiments/summarize.py` from this directory. The [measurements](evidence/measurements.csv), [capacity controls](evidence/limits.csv) and [same-order checks](evidence/matched.csv) contain no raw KV or prompt text.

To regenerate the full benchmark, use Linux with the dependencies above, safetensors, eight GPUs, ample host memory and an empty scratch directory with at least 25 GiB available. Set `QWEN_SNAPSHOT` to the directory with model weights and config. Set `FINEWEB_U24` to a binary sequence of unsigned 3-byte little-endian token IDs. Set `CAPTURE_DIR` to a dedicated scratch directory. Run the following from the project directory. Scratch KV files remain there for inspection. The capture refuses to overwrite an existing length directory.

```bash
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS=8 RESULTS_DIR=results
torchrun --standalone --nproc_per_node=8 experiments/capture.py 1000000 4
BUDGET_MIB=196 LAYOUT=byte SLOT_READ=1 python experiments/benchmark.py
BUDGET_MIB=224 LAYOUT=byte python experiments/benchmark.py
BUDGET_MIB=224 LAYOUT=bits python experiments/benchmark.py
python experiments/limits.py
python experiments/matched.py
python experiments/summarize.py
```

The inputs to the readers are the position bank and the query. Raw captured data are only used for writing and independent scoring. Use the committed source revision with the accompanying tables. Timings of offline validation are excluded from the accuracy tables.
