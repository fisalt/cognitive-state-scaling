# Position-indexed KV memory

[中文说明](README_zh.md) · [Measurements and reproduction](EXPERIMENTS.md) · [Cognitive State Scaling](https://github.com/fisalt/cognitive-state-scaling)

This inference reference binds a post-RoPE key, a value and an absolute position in a single multilevel path. It tests a specific question. Can a Boolean path count preserve order, repeated pairs and Softmax outputs at the same time?

**Yes, provided the position-to-content association is preserved and the encoded history fits.** On a continuous 1M-token Qwen3-4B capture, a fixed 196 MiB arena per KV head recovered all FP8 bytes and positions in the first four layers. A budget of only 20.25 MiB per head did not fit 1M. See [the measurements](EXPERIMENTS.md) for the distinction between a static dictionary and the memory of a particular history.

## Quick start

Use Python 3.10 or newer. Run from this directory, including when using the copy under `experimental/position_kv_memory`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python experiments/summarize.py
```

```python
import numpy as np
from position_kv import PositionBank, make_paths

# K and V are E4M3FN bit patterns. Byte 56 encodes +1.0.
k = np.zeros((3, 128), np.uint8)
v = np.zeros_like(k)
k[2, 0] = v[2, 0] = 56
q = np.zeros(128)
q[0] = np.sqrt(128.0)

bank = PositionBank(index_bytes=32, page_rows=2, max_rows=16, budget_bytes=65536)
bank.append(k[:2], v[:2])
bank.append_paths(make_paths(k[2:], v[2:], start=2, index_bytes=32))
out = bank.attention(q, mode="concat")
np.testing.assert_allclose(out[0], np.e / (2 + np.e))
np.testing.assert_allclose(bank.attention(q, mode="slots"), out)
paths = bank.restore()  # optional offline check
np.testing.assert_array_equal(paths[:, :256], np.concatenate((k, v), axis=1))
print(len(bank), bank.used_bytes, bank.budget_bytes)
```

Each instance represents one KV head and one sequence. A query has shape `[128]` or `[query_heads,128]`. For PyTorch inputs use `tensor.to(torch.float8_e4m3fn).contiguous().view(torch.uint8).cpu().numpy()` after applying the model's own rotation to K. Rotate Q with the same model convention before reading. Do not rotate V or apply a second rotation to K. The input domain of the losslessness claim starts at the FP8 bytes. The two NaN encodings can be stored but are rejected by attention.

## Path, dictionary and history

For a position field of $b\in\{16,32\}$ **bytes**, let $L=256+b$. The digits in $I_b(t)$ are little-endian unsigned bytes, never interpreted as FP8. The path and byte dictionary are

$$
p_t=[K_t,V_t,I_b(t)],\qquad C_{j,a}=a e_j,\qquad p_t=\sum_{j=0}^{L-1}C_{j,p_{t,j}}.
$$

This is a 272 or 288 level diagonal codebook with 256 slots per level. The codebook is implicit. `dense_dictionary(b)` materializes its $L\times256\times L$ byte tensor for inspection only. The lookup on K/V converts each selected byte to its FP8 numerical value. Keeping the byte representation through reconstruction preserves signed zeros too.

One slot per level is selected for every occupied position. Define the position-conditioned binary projections

$$
B_{j,r}(t)=\sum_{a=0}^{255}\mathbf 1[p_{t,j}=a]\,\mathrm{bit}_r(a),\qquad
a_j(t)=\sum_{r=0}^7 2^r B_{j,r}(t).
$$

There is a single row at $t$, so these projections determine its entire path. For a proposed word $p$ decode its last $b$ bytes as $t$. With starting position $s$ and committed length $N$ its mass is

$$
m(p)=\mathbf 1[s\le t<s+N]\prod_{j=0}^{L-1}\mathbf 1[p_j=a_j(t)].
$$

`path_mass` and `log_mass` implement this check. The first position is configurable. Positions must be consecutive and unique. The same KV pair at two positions has two positive paths and contributes twice. The ordered stream has one row per position. Dropping only the index preserves the unordered multiset, including multiplicities.

Adjacent counts alone cannot determine this relation. If two different rows have the same last V byte, swapping their position suffixes preserves every adjacent pair count. The full relation rejects both swapped paths. See [the tests](test_position_kv.py) and [real-data witnesses](evidence/limits.csv).

## Full read

For $q^+=[q,0_b]$ and $k^+=[k,I_b(t)]$, the logit is

$$
\ell(p)=\frac{(q^+)^\top k^+}{\sqrt{128}}+\log m(p),\qquad
o=\frac{\sum_p e^{\ell(p)}v_p}{\sum_p e^{\ell(p)}}.
$$

Zero padding removes the address from the dot product. The separate Boolean relation supplies the mask. Absent paths have log mass $-\infty$ and are never enumerated. The denominator uses the original key width. Set `stop=t` to read exactly the first $t$ committed rows without materializing a separate prefix.

| Mode | Computation |
| --- | --- |
| `concat` | Explicitly extend Q and K in each page. |
| `direct` | Eliminate the zero products and retain ordinary QK arithmetic. |
| `slots` | Tabulate per-coordinate contributions, accumulate one score per position, then sum attention weights into the 256 slots of each V level. |

The slot reader uses $D_{j,a}=q_j f(a)$, where $f$ decodes finite FP8 values. Each page contributes scores $\sum_j D_{j,p_{t,j}}/\sqrt{128}$ and value numerators $\sum_a f(a)\sum_{t:p_{t,128+j}=a}w_t$ for coordinate $j$. All readers maintain an online maximum, normalizer and weighted sum. The slot reader decodes integer slot IDs but never forms a floating-point KV matrix. No reader calls `restore()`.

## Physical state and limits

The `byte` layout packs the eight bits into one slot byte and transposes each page by level. The `bits` layout packs individual bit planes across positions. Both losslessly compress the resulting columns using Zstandard with checksums. An incomplete page stays in the reserved column buffer and participates in every applicable read. A page is an encoding unit, not a sliding window.

A single preallocated byte array includes a 128-byte header, the full offset directory, a tail of $L$ times the page size in bytes and the compressed pages. `used_bytes` charges the full directory and tail. Temporary codec buffers, reduction arrays, the shared 256-entry numeric table and Python object overhead are outside the history arena. `restore()` explicitly allocates an offline output. The published sizes are not process peak RSS or GPU allocation figures.

The relation retains the information of an ordered sequence in compressed form. At fixed byte and row caps, capacity exhaustion raises `CapacityError` and keeps the previous logical state readable. There is no eviction, hidden overflow map or external history replay. The fixed cap bounds capacity. It cannot make arbitrary streams compressible. For example, even a binary choice at each of $T$ positions gives $2^T$ ordered histories.

For fixed widths and page size the write pass takes linear work in the accepted token count. Each full query scans all occupied pages. A complete causal pass that calls this reader after every write is quadratic in the accepted prefix length. This release is a correctness baseline for position binding. It does not establish constant-time full retrieval, a training kernel or unlimited memory.
