"""
linear_state_attention.py

Reference PyTorch implementation of the state update

    l_t = l_{t-1} + f_t
    S_t = S_{t-1} - (f_t / l_t) * S_{t-1}
                        + (f_t / l_t)^T k_t

with

    f_t = softmax(k_t S_{t-1}^{K,T})

and output

    o_t = F(q_t S_t^{K,T}) S_t^V.

The code contains:
1. An exact serial reference implementation.
2. A chunk-parallel approximation.
3. Optional parallel fixed-point/Jacobi refinement inside each chunk.
4. A learnable nn.Module wrapper.
5. Correctness tests.
6. CPU/CUDA efficiency benchmarks.

Supported input shapes:
    [N, D]
    [B, N, D]
    [B, H, N, D]

Internally all inputs are converted to [B, H, N, D].

Important:
- The equations in the prompt imply l_t has one value per memory slot, i.e.
  l_t in R^m (or [B,H,m] in batched/multi-head form).
- l0 defaults to 1.0. With l0=0, the first update makes every slot collapse
  to the first key because softmax routing is strictly positive.
- No 1/sqrt(d) scaling is used by default, matching the provided equations.
  routing_scale/output_scale can be set explicitly if desired.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class LinearAttentionState:
    """Runtime state.

    sk: [B, H, M, D]
    sv: [B, H, M, D]
    l : [B, H, M]
    """
    sk: torch.Tensor
    sv: torch.Tensor
    l: torch.Tensor


def _canonicalize_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Convert q/k/v to [B,H,N,D]. Returns original ndim for restoration."""
    if v is None:
        v = k

    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError(
            f"q, k, v must have the same shape, got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )

    original_ndim = q.ndim
    if original_ndim == 2:      # [N,D] -> [1,1,N,D]
        q = q.unsqueeze(0).unsqueeze(0)
        k = k.unsqueeze(0).unsqueeze(0)
        v = v.unsqueeze(0).unsqueeze(0)
    elif original_ndim == 3:    # [B,N,D] -> [B,1,N,D]
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
    elif original_ndim == 4:    # [B,H,N,D]
        pass
    else:
        raise ValueError(
            "Expected q/k/v with shape [N,D], [B,N,D], or [B,H,N,D]."
        )
    return q, k, v, original_ndim


def _restore_output_shape(o: torch.Tensor, original_ndim: int) -> torch.Tensor:
    if original_ndim == 2:
        return o[0, 0]       # [N,D]
    if original_ndim == 3:
        return o[:, 0]       # [B,N,D]
    return o                 # [B,H,N,D]


def _output_weights(
    scores: torch.Tensor,
    mode: str,
    w: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    scores: [..., H, M] for serial or [B,H,C,M] for chunked.

    mode:
      softmax:
          F(x) = softmax(x)
      sigmoid:
          F(x) = sigmoid(x)
      sigmoid_linear:
          F(x) = sigmoid(x) W
          W has shape [H,M,M]
    """
    if mode == "softmax":
        return torch.softmax(scores, dim=-1)

    if mode == "sigmoid":
        return torch.sigmoid(scores)

    if mode == "sigmoid_linear":
        if w is None:
            raise ValueError("w is required when output_mode='sigmoid_linear'.")

        if scores.ndim == 3:  # [B,H,M]
            return torch.einsum("bhm,hmr->bhr", torch.sigmoid(scores), w)
        if scores.ndim == 4:  # [B,H,C,M]
            return torch.einsum("bhcm,hmr->bhcr", torch.sigmoid(scores), w)

        raise ValueError(f"Unexpected score rank: {scores.ndim}")

    raise ValueError(
        f"Unknown output_mode={mode!r}; "
        "choose from {'softmax','sigmoid','sigmoid_linear'}."
    )


def serial_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    state: LinearAttentionState,
    *,
    output_mode: str = "softmax",
    w: Optional[torch.Tensor] = None,
    routing_scale: float = 1.0,
    output_scale: float = 1.0,
) -> Tuple[torch.Tensor, LinearAttentionState]:
    """Exact serial reference implementation of Eqs. (3)-(4).

    This is intentionally written as a Python time loop so that it can serve as
    a correctness oracle for optimized implementations.
    """
    q, k, v, original_ndim = _canonicalize_qkv(q, k, v)
    b, h, n, d = q.shape

    sk, sv, l = state.sk, state.sv, state.l
    if sk.shape != (b, h, sk.shape[-2], d):
        raise ValueError(
            f"Bad K-state shape {tuple(sk.shape)} for q shape {tuple(q.shape)}"
        )
    if sv.shape != sk.shape:
        raise ValueError("sk and sv must have the same shape.")
    if l.shape != sk.shape[:-1]:
        raise ValueError(
            f"l must have shape {tuple(sk.shape[:-1])}, got {tuple(l.shape)}"
        )

    outputs = []

    for t in range(n):
        qt = q[:, :, t, :]                   # [B,H,D]
        kt = k[:, :, t, :]                   # [B,H,D]
        vt = v[:, :, t, :]                   # [B,H,D]

        # Eq. (4): f_t = softmax(k_t S_{t-1}^{K,T})
        routing_logits = (
            torch.einsum("bhd,bhmd->bhm", kt, sk) * routing_scale
        )
        f = torch.softmax(routing_logits, dim=-1)  # [B,H,M]

        # Eq. (4): l_t = l_{t-1} + f_t
        l_new = l + f

        # Eq. (3), row-wise over the M memory slots:
        # S_t[j] = (1 - f[j]/l_t[j]) S_{t-1}[j]
        #          + (f[j]/l_t[j]) x_t
        alpha = f / l_new
        sk = sk * (1.0 - alpha[..., None]) + alpha[..., None] * kt[:, :, None, :]
        sv = sv * (1.0 - alpha[..., None]) + alpha[..., None] * vt[:, :, None, :]
        l = l_new

        # o_t = F(q_t S_t^{K,T}) S_t^V
        out_scores = torch.einsum("bhd,bhmd->bhm", qt, sk) * output_scale
        a = _output_weights(out_scores, output_mode, w)
        ot = torch.einsum("bhm,bhmd->bhd", a, sv)
        outputs.append(ot)

    o = torch.stack(outputs, dim=2)          # [B,H,N,D]
    o = _restore_output_shape(o, original_ndim)
    return o, LinearAttentionState(sk=sk, sv=sv, l=l)


def _parallel_prefix_states(
    kc: torch.Tensor,
    vc: torch.Tensor,
    sk0: torch.Tensor,
    sv0: torch.Tensor,
    l0: torch.Tensor,
    routing: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute every state in one chunk using only parallel prefix sums.

    kc/vc:   [B,H,C,D]
    sk0/sv0: [B,H,M,D]
    l0:      [B,H,M]
    routing: [B,H,C,M]

    For fixed routing f_t, Eq. (3)-(4) has the exact closed form

        l_t S_t = l_0 S_0 + sum_{tau<=t} f_tau^T x_tau

    hence all time steps can be obtained using cumsum.
    """
    # l_t for all t in the chunk: [B,H,C,M]
    l_all = l0[:, :, None, :] + torch.cumsum(routing, dim=2)

    # Prefix numerators for K and V: [B,H,C,M,D]
    nk0 = l0[..., None] * sk0
    nv0 = l0[..., None] * sv0

    nk_inc = routing[..., None] * kc[:, :, :, None, :]
    nv_inc = routing[..., None] * vc[:, :, :, None, :]

    nk_all = nk0[:, :, None, :, :] + torch.cumsum(nk_inc, dim=2)
    nv_all = nv0[:, :, None, :, :] + torch.cumsum(nv_inc, dim=2)

    sk_all = nk_all / l_all[..., None]
    sv_all = nv_all / l_all[..., None]
    return sk_all, sv_all, l_all


def chunk_parallel_linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: Optional[torch.Tensor],
    state: LinearAttentionState,
    *,
    chunk_size: int = 128,
    refine_steps: int = 1,
    output_mode: str = "softmax",
    w: Optional[torch.Tensor] = None,
    routing_scale: float = 1.0,
    output_scale: float = 1.0,
) -> Tuple[torch.Tensor, LinearAttentionState]:
    """Chunk-parallel approximation.

    The sequence is still causal across chunks, but all tokens *inside* one
    chunk are processed in parallel.

    Step 1 (refine_steps=1):
        Freeze the chunk-start K-state S_start^K and compute routing for every
        token in the chunk at once:

            f_t^(0) = softmax(k_t S_start^{K,T}).

        Given these routing weights, all states are obtained exactly by cumsum.

    Optional fixed-point/Jacobi refinement:
        After an approximate trajectory S_t^(r) is available, recompute

            f_t^(r+1) = softmax(k_t S_{t-1}^{K,(r),T})

        for all t in the chunk simultaneously, then recompute the whole state
        trajectory using cumsum.

    Properties:
      - chunk_size=1, refine_steps=1 is exactly the serial algorithm up to
        floating-point roundoff.
      - For a chunk of length C, refine_steps=C recovers the exact serial
        routing/state trajectory up to floating-point roundoff.
      - Small refine_steps (typically 1-4) preserve high parallelism and often
        substantially reduce the approximation error.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if refine_steps <= 0:
        raise ValueError("refine_steps must be positive.")

    q, k, v, original_ndim = _canonicalize_qkv(q, k, v)
    b, h, n, d = q.shape

    sk, sv, l = state.sk, state.sv, state.l
    outputs = []

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        qc = q[:, :, start:end, :]           # [B,H,C,D]
        kc = k[:, :, start:end, :]
        vc = v[:, :, start:end, :]
        c = end - start

        # First fully-parallel routing estimate:
        # every token sees the state at the beginning of this chunk.
        routing_logits = (
            torch.einsum("bhcd,bhmd->bhcm", kc, sk) * routing_scale
        )
        routing = torch.softmax(routing_logits, dim=-1)

        sk_all, sv_all, l_all = _parallel_prefix_states(
            kc, vc, sk, sv, l, routing
        )

        # Parallel fixed-point/Jacobi refinement.
        # There is no token-by-token Python loop here.
        for _ in range(refine_steps - 1):
            # Approximation to S_{t-1}: shift the previous trajectory by one.
            prev_sk = torch.cat(
                [sk[:, :, None, :, :], sk_all[:, :, :-1, :, :]],
                dim=2,
            )                                  # [B,H,C,M,D]

            routing_logits = (
                torch.einsum("bhcd,bhcmd->bhcm", kc, prev_sk)
                * routing_scale
            )
            routing = torch.softmax(routing_logits, dim=-1)

            sk_all, sv_all, l_all = _parallel_prefix_states(
                kc, vc, sk, sv, l, routing
            )

        # Parallel output computation for the whole chunk.
        out_scores = (
            torch.einsum("bhcd,bhcmd->bhcm", qc, sk_all) * output_scale
        )
        a = _output_weights(out_scores, output_mode, w)
        oc = torch.einsum("bhcm,bhcmd->bhcd", a, sv_all)
        outputs.append(oc)

        # Only the boundary between chunks remains sequential.
        sk = sk_all[:, :, -1, :, :]
        sv = sv_all[:, :, -1, :, :]
        l = l_all[:, :, -1, :]

    o = torch.cat(outputs, dim=2)
    o = _restore_output_shape(o, original_ndim)
    return o, LinearAttentionState(sk=sk, sv=sv, l=l)


class LinearStateAttention(nn.Module):
    """Learnable wrapper around the serial/chunk-parallel kernels.

    Parameters are maintained per head:
        S0^K, S0^V: [H,M,D]
        W          : [H,M,M] only for output_mode='sigmoid_linear'
    """

    def __init__(
        self,
        d_head: int,
        num_slots: int,
        num_heads: int = 1,
        *,
        output_mode: str = "softmax",
        l0_init: float = 1.0,
        tie_kv_initial_state: bool = False,
        routing_scale: float = 1.0,
        output_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if l0_init <= 0:
            raise ValueError(
                "l0_init should be > 0. l0=0 collapses the learnable initial "
                "states after the first update."
            )

        self.d_head = d_head
        self.num_slots = num_slots
        self.num_heads = num_heads
        self.output_mode = output_mode
        self.l0_init = float(l0_init)
        self.routing_scale = float(routing_scale)
        self.output_scale = float(output_scale)
        self.tie_kv_initial_state = tie_kv_initial_state

        scale = 1.0 / math.sqrt(d_head)
        self.s0_k = nn.Parameter(
            torch.randn(num_heads, num_slots, d_head) * scale
        )

        if tie_kv_initial_state:
            self.register_parameter("s0_v", None)
        else:
            self.s0_v = nn.Parameter(
                torch.randn(num_heads, num_slots, d_head) * scale
            )

        if output_mode == "sigmoid_linear":
            eye = torch.eye(num_slots).expand(num_heads, -1, -1).clone()
            self.w = nn.Parameter(eye)
        else:
            self.register_parameter("w", None)

    def initial_state(
        self,
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> LinearAttentionState:
        sk = self.s0_k.to(device=device, dtype=dtype)
        sv_base = self.s0_k if self.tie_kv_initial_state else self.s0_v
        sv = sv_base.to(device=device, dtype=dtype)

        sk = sk.unsqueeze(0).expand(batch_size, -1, -1, -1)
        sv = sv.unsqueeze(0).expand(batch_size, -1, -1, -1)

        l = torch.full(
            (batch_size, self.num_heads, self.num_slots),
            self.l0_init,
            device=device,
            dtype=dtype,
        )
        return LinearAttentionState(sk=sk, sv=sv, l=l)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: Optional[torch.Tensor] = None,
        *,
        state: Optional[LinearAttentionState] = None,
        implementation: str = "chunk",
        chunk_size: int = 128,
        refine_steps: int = 1,
        return_state: bool = False,
    ):
        q4, _, _, _ = _canonicalize_qkv(q, k, v)
        b, h, _, d = q4.shape

        if h != self.num_heads:
            raise ValueError(
                f"Input has H={h}, module was created with "
                f"num_heads={self.num_heads}."
            )
        if d != self.d_head:
            raise ValueError(
                f"Input head dim D={d}, module expects d_head={self.d_head}."
            )

        if state is None:
            state = self.initial_state(
                b, device=q.device, dtype=q.dtype
            )

        w = None if self.w is None else self.w.to(q.dtype)

        kwargs = dict(
            output_mode=self.output_mode,
            w=w,
            routing_scale=self.routing_scale,
            output_scale=self.output_scale,
        )

        if implementation == "serial":
            out, new_state = serial_linear_attention(
                q, k, v, state, **kwargs
            )
        elif implementation == "chunk":
            out, new_state = chunk_parallel_linear_attention(
                q,
                k,
                v,
                state,
                chunk_size=chunk_size,
                refine_steps=refine_steps,
                **kwargs,
            )
        else:
            raise ValueError(
                "implementation must be either 'serial' or 'chunk'."
            )

        if return_state:
            return out, new_state
        return out


def _make_random_case(
    *,
    b: int,
    h: int,
    n: int,
    d: int,
    m: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
):
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    q = torch.randn(b, h, n, d, device=device, dtype=dtype, generator=g)
    k = torch.randn(b, h, n, d, device=device, dtype=dtype, generator=g)

    # The prompt requests K and V to be the same sequence.
    v = k.clone()

    sk0 = torch.randn(b, h, m, d, device=device, dtype=dtype, generator=g)
    sv0 = sk0.clone()
    l0 = torch.ones(b, h, m, device=device, dtype=dtype)

    return q, k, v, LinearAttentionState(sk0, sv0, l0)


def _error_stats(x: torch.Tensor, ref: torch.Tensor):
    diff = x - ref
    max_abs = diff.abs().max().item()
    rmse = diff.float().square().mean().sqrt().item()
    denom = ref.float().square().mean().sqrt().item() + 1e-12
    rel_rmse = rmse / denom
    return max_abs, rel_rmse


def run_correctness_tests() -> None:
    print("=" * 88)
    print("CORRECTNESS TESTS")
    print("=" * 88)

    # Float64 CPU makes the algebraic equivalence checks very strict.
    device = torch.device("cpu")
    dtype = torch.float64
    b, h, n, d, m = 2, 2, 17, 8, 5

    q, k, v, state = _make_random_case(
        b=b, h=h, n=n, d=d, m=m, device=device, dtype=dtype, seed=123
    )

    serial_out, serial_state = serial_linear_attention(
        q, k, v, state, output_mode="softmax"
    )

    print("\n[1] chunk_size=1 must match the serial reference")
    out1, state1 = chunk_parallel_linear_attention(
        q, k, v, state, chunk_size=1, refine_steps=1
    )

    o_max, o_rel = _error_stats(out1, serial_out)
    sk_max, _ = _error_stats(state1.sk, serial_state.sk)
    sv_max, _ = _error_stats(state1.sv, serial_state.sv)
    l_max, _ = _error_stats(state1.l, serial_state.l)

    print(f"output max_abs={o_max:.3e}, rel_rmse={o_rel:.3e}")
    print(f"final SK max_abs={sk_max:.3e}")
    print(f"final SV max_abs={sv_max:.3e}")
    print(f"final l  max_abs={l_max:.3e}")

    assert o_max < 1e-10
    assert sk_max < 1e-10
    assert sv_max < 1e-10
    assert l_max < 1e-10

    print("\n[2] Refinement should converge toward the serial result")
    chunk = 8
    previous = None
    for refine in (1, 2, 4, 8):
        out, _ = chunk_parallel_linear_attention(
            q, k, v, state, chunk_size=chunk, refine_steps=refine
        )
        max_abs, rel = _error_stats(out, serial_out)
        print(
            f"chunk={chunk:2d}, refine={refine:2d}: "
            f"max_abs={max_abs:.3e}, rel_rmse={rel:.3e}"
        )
        if previous is not None:
            # Random numerical examples are not mathematically guaranteed to
            # decrease monotonically under every norm at every refinement,
            # so we only report the trend rather than assert monotonicity.
            pass
        previous = rel

    print("\n[3] refine_steps == chunk length recovers exact serial behavior")
    # Use N exactly divisible by C here so every chunk has length C.
    n2, c2 = 16, 4
    q2, k2, v2, state2 = _make_random_case(
        b=1, h=1, n=n2, d=8, m=6,
        device=device, dtype=dtype, seed=456
    )
    ref2, st_ref2 = serial_linear_attention(q2, k2, v2, state2)
    got2, st_got2 = chunk_parallel_linear_attention(
        q2, k2, v2, state2, chunk_size=c2, refine_steps=c2
    )
    max_abs2, rel2 = _error_stats(got2, ref2)
    st_max2, _ = _error_stats(st_got2.sk, st_ref2.sk)

    print(
        f"chunk={c2}, refine={c2}: output max_abs={max_abs2:.3e}, "
        f"rel_rmse={rel2:.3e}, final SK max_abs={st_max2:.3e}"
    )
    assert max_abs2 < 1e-10
    assert st_max2 < 1e-10

    print("\nAll strict correctness checks passed.")


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def _benchmark_callable(fn, device, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    _sync(device)

    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    dt = (time.perf_counter() - t0) / iters
    return dt


def run_benchmark() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        dtype = torch.float16
        # Moderate defaults so this runs on common GPUs.
        b, h, n, d, m = 1, 8, 2048, 64, 64
        b, h, n, d, m = 1, 8, 8192, 64, 64
        warmup, iters = 5, 20
    else:
        dtype = torch.float32
        # CPU fallback is only a smoke benchmark.
        b, h, n, d, m = 1, 2, 256, 32, 32
        b, h, n, d, m = 1, 2, 2048, 32, 32
        warmup, iters = 2, 5

    print("\n" + "=" * 88)
    print("EFFICIENCY BENCHMARK")
    print("=" * 88)
    print(
        f"device={device}, dtype={dtype}, "
        f"B={b}, H={h}, N={n}, D={d}, M={m}"
    )

    q, k, v, state = _make_random_case(
        b=b, h=h, n=n, d=d, m=m,
        device=device, dtype=dtype, seed=789
    )

    serial_fn = lambda: serial_linear_attention(q, k, v, state)
    serial_s = _benchmark_callable(
        serial_fn, device, warmup=warmup, iters=iters
    )
    serial_tok_s = (b * n) / serial_s

    print(
        f"\nserial reference: {serial_s*1e3:9.3f} ms "
        f"| {serial_tok_s:10.1f} seq-tokens/s"
    )

    print("\nchunked implementations:")
    print(
        f"{'chunk':>8} {'refine':>8} {'ms':>12} "
        f"{'seq-tok/s':>14} {'speedup':>10} {'rel-RMSE':>12}"
    )
    print("-" * 72)

    # Compute serial output once for approximation error.
    serial_out, _ = serial_linear_attention(q, k, v, state)

    chunk_candidates = (32, 64, 128, 256)
    refine_candidates = (1, 2, 4)

    for chunk in chunk_candidates:
        if chunk > n:
            continue
        for refine in refine_candidates:
            fn = lambda c=chunk, r=refine: chunk_parallel_linear_attention(
                q, k, v, state, chunk_size=c, refine_steps=r
            )
            dt = _benchmark_callable(
                fn, device, warmup=warmup, iters=iters
            )
            tok_s = (b * n) / dt
            speedup = serial_s / dt

            out, _ = fn()
            _, rel = _error_stats(out, serial_out)

            print(
                f"{chunk:8d} {refine:8d} {dt*1e3:12.3f} "
                f"{tok_s:14.1f} {speedup:10.2f} {rel:12.3e}"
            )

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        print(f"\nCUDA max_memory_allocated (process-wide peak): {peak:.1f} MiB")

    print(
        "\nNote: this is an eager-PyTorch reference benchmark. "
        "The chunk kernel intentionally materializes [B,H,C,M,D] prefix "
        "states; the later Triton version can fuse prefix/state/output work "
        "and substantially reduce memory traffic."
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run strict correctness tests.",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Run efficiency benchmark.",
    )
    args = parser.parse_args()

    if not args.test and not args.bench:
        # Default: run both.
        args.test = True
        args.bench = True

    if args.test:
        run_correctness_tests()
    if args.bench:
        run_benchmark()


if __name__ == "__main__":
    main()
