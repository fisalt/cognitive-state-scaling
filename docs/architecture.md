# Architecture

## State taxonomy

Cognitive State Scaling separates three stores that are often conflated:

1. **Implicit neural state** — model parameters, updated slowly.
2. **Explicit neural state** — recurrent matrices, codebooks, summaries, and routing
   structures that participate directly in inference.
3. **Evidence state** — source-addressable observations and external records.

The working context is a fourth, transient surface. A correct evaluation reports all four.

## Memory plane and compute plane

The memory plane owns state identity, version, provenance, retention, and tier placement. The
compute plane receives only the active subset selected for a token or chunk. A future runtime
will map hot state to HBM, warm state to CPU DRAM, cold state to SSD, and archival state to
distributed object storage.

```mermaid
flowchart TB
    Q[query / current event] --> R[coarse router]
    R --> H[hot active state in HBM]
    R -. miss .-> W[warm state in CPU DRAM]
    W -. fetch .-> C[cold state on SSD/object store]
    H --> U[online update]
    U --> H
    U --> P[provenance log]
    H --> K[slow consolidation]
    K --> T[model parameters]
```

## Two-stage RSA state orientation

For slot width $m$ and head width $d$, the first recurrence maps $d\to m$ and the second
maps $m\to d$. Their states therefore have different layouts:

| Stage | Query/key width | Value width | State |
|---|---:|---:|---:|
| Inner routing | $d$ | $m$ | $H^{in}\in\mathbb R^{d\times m}$ |
| Outer retrieval | $m$ | $d$ | $H^{out}\in\mathbb R^{m\times d}$ |

This is why a transpose-aware implementation must define whether a vector gate follows the
key axis, value/slot axis, or time. The reference implementation uses an unambiguous scalar
temporal decay. Optimized vector-gate kernels must document and test the axis explicitly.

## State lifecycle

The current API already supports zero initialization, learned initialization, explicit state
input/output, detachment, and token streaming. The intended lifecycle adds:

`create → update → snapshot → fork → merge → transfer → consolidate → forget`

Each transition should be deterministic under a recorded operator revision and carry
provenance metadata.
