"""True current-state-query chunkwise RSA without ABC.

Each chunk queries its exact boundary state with a custom Triton kernel.  Once
the nonlinear routes are fixed inside that chunk, normalized state updates and
attention are evaluated with tensor-core matrix products.  The custom backward
manually reverses this two-stage graph across chunk boundaries.
"""

from dataclasses import dataclass
import math

import torch
import triton
import triton.language as tl


@dataclass
class RSAState:
    sk: torch.Tensor
    sv: torch.Tensor
    l: torch.Tensor


@triton.jit
def _rsa_route_fwd_kernel(
    K, SK, F,
    START,
    T: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BC: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    GAMMA: tl.constexpr,
):
    i_c = tl.program_id(0)
    i_bh = tl.program_id(1)
    oc = i_c * BC + tl.arange(0, BC)
    om = tl.arange(0, BM)
    od = tl.arange(0, BD)

    mk = (oc[:, None] < C) & (od[None, :] < D)
    ms = (om[:, None] < M) & (od[None, :] < D)
    k = tl.load(K + (i_bh * T + START + oc[:, None]) * D + od[None, :], mask=mk, other=0.0)
    sk = tl.load(SK + (i_bh * M + om[:, None]) * D + od[None, :], mask=ms, other=0.0)
    # State is FP32, but routing GEMM intentionally uses the activation dtype
    # on tensor cores, matching the efficient PyTorch/Triton training path.
    sk = sk.to(k.dtype)
    logits = tl.dot(k, tl.trans(sk), allow_tf32=False) * GAMMA
    logits = tl.where(om[None, :] < M, logits, -float("inf"))
    logits = tl.where(oc[:, None] < C, logits, -float("inf"))
    logits = logits - tl.max(logits, axis=1)[:, None]
    p = tl.exp(logits)
    p = tl.where((oc[:, None] < C) & (om[None, :] < M), p, 0.0)
    p = p / tl.sum(p, axis=1)[:, None]
    tl.store(
        F + (i_bh * T + START + oc[:, None]) * M + om[None, :],
        p,
        mask=(oc[:, None] < C) & (om[None, :] < M),
    )


def _route_triton(k, sk, f, start, c, gamma):
    _, _, t, d = k.shape
    m = sk.shape[-2]
    bh = k.shape[0] * k.shape[1]
    bc = 32
    bm = triton.next_power_of_2(m)
    bd = triton.next_power_of_2(d)
    _rsa_route_fwd_kernel[(triton.cdiv(c, bc), bh)](
        k, sk, f, start,
        T=t, C=c, M=m, D=d, BC=bc, BM=bm, BD=bd,
        GAMMA=float(gamma), num_warps=8 if d >= 64 else 4,
    )


@triton.jit
def _rsa_state_update_kernel(
    K, V, F, SK, SV, L, BSK, BSV, BL,
    START,
    CHUNK_ID: tl.constexpr,
    T: tl.constexpr,
    C: tl.constexpr,
    BH: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    BC: tl.constexpr,
):
    i_m, i_d, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    om = i_m * BM + tl.arange(0, BM)
    od = i_d * BD + tl.arange(0, BD)
    oc = tl.arange(0, BC)
    mm = om < M
    md = od < D
    mc = oc < C

    state_ptr = (i_bh * M + om[:, None]) * D + od[None, :]
    sk = tl.load(SK + state_ptr, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
    sv = tl.load(SV + state_ptr, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
    l = tl.load(L + i_bh * M + om, mask=mm, other=1.0).to(tl.float32)

    bound_ptr = ((CHUNK_ID * BH + i_bh) * M + om[:, None]) * D + od[None, :]
    tl.store(BSK + bound_ptr, sk, mask=mm[:, None] & md[None, :])
    tl.store(BSV + bound_ptr, sv, mask=mm[:, None] & md[None, :])
    if i_d == 0:
        tl.store(BL + (CHUNK_ID * BH + i_bh) * M + om, l, mask=mm)

    f = tl.load(
        F + (i_bh * T + START + oc[:, None]) * M + om[None, :],
        mask=mc[:, None] & mm[None, :], other=0.0,
    )
    k = tl.load(
        K + (i_bh * T + START + oc[:, None]) * D + od[None, :],
        mask=mc[:, None] & md[None, :], other=0.0,
    )
    v = tl.load(
        V + (i_bh * T + START + oc[:, None]) * D + od[None, :],
        mask=mc[:, None] & md[None, :], other=0.0,
    )
    fd = f.to(k.dtype)
    add_k = tl.dot(tl.trans(fd), k, allow_tf32=False)
    add_v = tl.dot(tl.trans(fd), v, allow_tf32=False)
    l1 = l + tl.sum(f, axis=0)
    sk1 = (l[:, None] * sk + add_k) / l1[:, None]
    sv1 = (l[:, None] * sv + add_v) / l1[:, None]
    tl.store(SK + state_ptr, sk1, mask=mm[:, None] & md[None, :])
    tl.store(SV + state_ptr, sv1, mask=mm[:, None] & md[None, :])
    if i_d == 0:
        tl.store(L + i_bh * M + om, l1, mask=mm)


@triton.jit
def _rsa_output_fwd_kernel(
    Q, K, V, F, BSK, BSV, BL, O,
    T: tl.constexpr,
    BH: tl.constexpr,
    NC: tl.constexpr,
    C: tl.constexpr,
    M: tl.constexpr,
    D: tl.constexpr,
    BQ: tl.constexpr,
    BM: tl.constexpr,
    BD: tl.constexpr,
    SCALE: tl.constexpr,
):
    i_q = tl.program_id(0)
    i_cb = tl.program_id(1)
    i_c, i_bh = i_cb // BH, i_cb % BH
    oq = i_q * BQ + tl.arange(0, BQ)
    oc = tl.arange(0, C)
    om = tl.arange(0, BM)
    od = tl.arange(0, BD)
    start = i_c * C
    mq = (oq < C) & (start + oq < T)
    mc = (start + oc) < T
    mm = om < M
    md = od < D

    q = tl.load(
        Q + (i_bh * T + start + oq[:, None]) * D + od[None, :],
        mask=mq[:, None] & md[None, :], other=0.0,
    )
    k = tl.load(
        K + (i_bh * T + start + oc[:, None]) * D + od[None, :],
        mask=mc[:, None] & md[None, :], other=0.0,
    )
    v = tl.load(
        V + (i_bh * T + start + oc[:, None]) * D + od[None, :],
        mask=mc[:, None] & md[None, :], other=0.0,
    )
    f = tl.load(
        F + (i_bh * T + start + oc[:, None]) * M + om[None, :],
        mask=mc[:, None] & mm[None, :], other=0.0,
    )
    state_ptr = ((i_c * BH + i_bh) * M + om[:, None]) * D + od[None, :]
    sk = tl.load(BSK + state_ptr, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
    sv = tl.load(BSV + state_ptr, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
    l0 = tl.load(BL + (i_c * BH + i_bh) * M + om, mask=mm, other=1.0).to(tl.float32)

    causal = (oc[None, :] <= oq[:, None]) & mc[None, :] & mq[:, None]
    causal_f = causal.to(q.dtype)
    l = l0[None, :] + tl.dot(causal_f, f.to(q.dtype), allow_tf32=False)
    n0 = (sk * l0[:, None]).to(q.dtype)
    qk = tl.dot(q, tl.trans(k), allow_tf32=False) * SCALE
    qk = tl.where(causal, qk, 0.0)
    x = tl.dot(q, tl.trans(n0), allow_tf32=False) * SCALE
    x += tl.dot(qk.to(q.dtype), f.to(q.dtype), allow_tf32=False)
    scores = tl.where(mm[None, :] & mq[:, None], x / l, -float("inf"))
    scores -= tl.max(scores, axis=1)[:, None]
    a = tl.exp(scores)
    a = tl.where(mm[None, :] & mq[:, None], a, 0.0)
    a /= tl.sum(a, axis=1)[:, None]
    w = a / l
    p0 = (sv * l0[:, None]).to(q.dtype)
    out = tl.dot(w.to(q.dtype), p0, allow_tf32=False)
    history = tl.dot(w.to(q.dtype), tl.trans(f.to(q.dtype)), allow_tf32=False)
    history = tl.where(causal, history, 0.0)
    out += tl.dot(history.to(q.dtype), v, allow_tf32=False)
    tl.store(
        O + (i_bh * T + start + oq[:, None]) * D + od[None, :],
        out,
        mask=mq[:, None] & md[None, :],
    )


def _forward_triton_chunked(q, k, v, sk0, sv0, l0, chunk_size, gamma, scale):
    b, h, t, d = q.shape
    bh, m = b * h, sk0.shape[-2]
    nc = (t + chunk_size - 1) // chunk_size
    f = torch.empty((b, h, t, m), device=q.device, dtype=torch.float32)
    bsk = torch.empty((nc, b, h, m, d), device=q.device, dtype=torch.float32)
    bsv = torch.empty_like(bsk)
    bl = torch.empty((nc, b, h, m), device=q.device, dtype=torch.float32)
    sk, sv, l = sk0.float().contiguous().clone(), sv0.float().contiguous().clone(), l0.float().contiguous().clone()
    bm, bd = 16, 32
    bc = triton.next_power_of_2(chunk_size)
    for cid in range(nc):
        start = cid * chunk_size
        c = min(chunk_size, t - start)
        _route_triton(k, sk, f, start, c, gamma)
        _rsa_state_update_kernel[(triton.cdiv(m, bm), triton.cdiv(d, bd), bh)](
            k, v, f, sk, sv, l, bsk, bsv, bl, start,
            CHUNK_ID=cid, T=t, C=c, BH=bh, M=m, D=d, BM=bm, BD=bd, BC=triton.next_power_of_2(c),
            num_warps=4,
        )
    out = torch.empty_like(q)
    bq = 16
    _rsa_output_fwd_kernel[(triton.cdiv(chunk_size, bq), nc * bh)](
        q, k, v, f, bsk, bsv, bl, out,
        T=t, BH=bh, NC=nc, C=chunk_size, M=m, D=d,
        BQ=bq, BM=triton.next_power_of_2(m), BD=triton.next_power_of_2(d),
        SCALE=float(scale), num_warps=8,
    )
    return out, sk, sv, l, f, bsk, bsv, bl


def _causal(c, device):
    return torch.ones((c, c), device=device, dtype=torch.bool).tril_()


def _forward_fixed_routes(q, k, v, f, sk0, sv0, l0, scale):
    """One exact fixed-route chunk; all tensors are [B,H,...]."""
    dtype = q.dtype
    c = q.shape[2]
    ft = f.to(dtype)
    n0 = l0[..., None] * sk0
    p0 = l0[..., None] * sv0
    l = l0[:, :, None, :] + f.cumsum(dim=2)
    mask = _causal(c, q.device)

    qk = torch.matmul(q, k.transpose(-1, -2)) * scale
    qk = qk.masked_fill(~mask, 0)
    x = (
        torch.matmul(q, n0.to(dtype).transpose(-1, -2)) * scale
        + torch.matmul(qk, ft)
    )
    scores = x.float() / l
    a = torch.softmax(scores, dim=-1)
    w = (a / l).to(dtype)
    history = torch.matmul(w, ft.transpose(-1, -2)).masked_fill(~mask, 0)
    out = torch.matmul(w, p0.to(dtype)) + torch.matmul(history, v)

    l1 = l0 + f.sum(dim=2)
    nk1 = n0 + torch.matmul(ft.transpose(-1, -2), k).float()
    nv1 = p0 + torch.matmul(ft.transpose(-1, -2), v).float()
    sk1 = nk1 / l1[..., None]
    sv1 = nv1 / l1[..., None]
    return out, sk1, sv1, l1


def _backward_fixed_routes(q, k, v, f, sk0, sv0, l0, go, gsk1, gsv1, gl1, scale, gamma):
    """Manual reverse of `_forward_fixed_routes`, including route gradients."""
    dtype = q.dtype
    c = q.shape[2]
    ft = f.to(dtype)
    n0 = l0[..., None] * sk0
    p0 = l0[..., None] * sv0
    l = l0[:, :, None, :] + f.cumsum(dim=2)
    mask = _causal(c, q.device)

    qk = (torch.matmul(q, k.transpose(-1, -2)) * scale).masked_fill(~mask, 0)
    x = torch.matmul(q, n0.to(dtype).transpose(-1, -2)) * scale + torch.matmul(qk, ft)
    scores = x.float() / l
    a = torch.softmax(scores, dim=-1)
    w = (a / l).to(dtype)
    z = torch.matmul(w, ft.transpose(-1, -2))
    history = z.masked_fill(~mask, 0)

    l1 = l0 + f.sum(dim=2)
    nk1 = n0 + torch.matmul(ft.transpose(-1, -2), k).float()
    nv1 = p0 + torch.matmul(ft.transpose(-1, -2), v).float()
    sk1, sv1 = nk1 / l1[..., None], nv1 / l1[..., None]

    # Final normalized states.
    dnk1 = gsk1 / l1[..., None]
    dnv1 = gsv1 / l1[..., None]
    dl1 = gl1 - (gsk1 * sk1).sum(-1) / l1 - (gsv1 * sv1).sum(-1) / l1
    dn0 = dnk1.clone()
    dp0 = dnv1.clone()
    df = dl1[:, :, None, :].expand_as(f).clone()
    dk = torch.matmul(ft, dnk1.to(dtype)).float()
    dv = torch.matmul(ft, dnv1.to(dtype)).float()
    df += torch.matmul(k, dnk1.to(dtype).transpose(-1, -2)).float()
    df += torch.matmul(v, dnv1.to(dtype).transpose(-1, -2)).float()
    dl0 = dl1.clone()

    # O = W P0 + tril(W F^T) V.
    dw = torch.matmul(go, p0.to(dtype).transpose(-1, -2)).float()
    dp0 += torch.matmul(w.transpose(-1, -2), go).float()
    dh = torch.matmul(go, v.transpose(-1, -2)).masked_fill(~mask, 0)
    dv += torch.matmul(history.transpose(-1, -2), go).float()
    dw += torch.matmul(dh, ft).float()
    df += torch.matmul(dh.transpose(-1, -2), w).float()

    # W=A/L; A=softmax(X/L).
    da = dw / l
    dl = -dw * a / l.square()
    ds = a * (da - (a * da).sum(dim=-1, keepdim=True))
    dx = ds / l
    dl += -ds * scores / l

    # X = Q N0^T + tril(Q K^T) F.
    dxf = dx.to(dtype)
    dq = (torch.matmul(dxf, n0.to(dtype)) * scale).float()
    dn0 += (torch.matmul(dxf.transpose(-1, -2), q) * scale).float()
    dqk = torch.matmul(dxf, ft.transpose(-1, -2)).masked_fill(~mask, 0)
    df += torch.matmul(qk.transpose(-1, -2), dxf).float()
    dq += (torch.matmul(dqk, k) * scale).float()
    dk += (torch.matmul(dqk.transpose(-1, -2), q) * scale).float()

    # L_i=l0+sum_{j<=i}F_j.
    dl0 += dl.sum(dim=2)
    df += torch.flip(torch.cumsum(torch.flip(dl, dims=(2,)), dim=2), dims=(2,))

    # N0=l0*S0, P0=l0*V0.
    dsk0 = dn0 * l0[..., None]
    dsv0 = dp0 * l0[..., None]
    dl0 += (dn0 * sk0).sum(-1) + (dp0 * sv0).sum(-1)

    # F=softmax(gamma K S0^T), the nonlinear current-state query.
    dz = f * (df - (f * df).sum(dim=-1, keepdim=True))
    dk += (torch.matmul(dz.to(dtype), sk0.to(dtype)) * gamma).float()
    dsk0 += (torch.matmul(dz.to(dtype).transpose(-1, -2), k) * gamma).float()
    return dq, dk, dv, dsk0, dsv0, dl0


def _output_backward_batched(q, k, v, f, bsk, bsv, bl, go, chunk_size, scale):
    """All chunk-local output derivatives in parallel; no boundary recurrence."""
    b, h, t, d = q.shape
    nc, m = bsk.shape[0], bsk.shape[-2]
    if t != nc * chunk_size:
        raise ValueError("v4 batched backward currently requires T divisible by chunk_size")
    # [NC,B,H,C,*], matching the boundary tape.
    def chunks(x):
        return x.reshape(b, h, nc, chunk_size, *x.shape[3:]).permute(2, 0, 1, 3, *range(4, x.ndim + 1))

    qc, kc, vc, fc, gc = map(chunks, (q, k, v, f, go))
    dtype = q.dtype
    ft = fc.to(dtype)
    n0 = bl[..., None] * bsk
    p0 = bl[..., None] * bsv
    l = bl[..., None, :] + fc.cumsum(dim=3)
    mask = _causal(chunk_size, q.device)
    qk = (torch.matmul(qc, kc.transpose(-1, -2)) * scale).masked_fill(~mask, 0)
    x = torch.matmul(qc, n0.to(dtype).transpose(-1, -2)) * scale + torch.matmul(qk, ft)
    scores = x.float() / l
    a = torch.softmax(scores, dim=-1)
    w = (a / l).to(dtype)
    history = torch.matmul(w, ft.transpose(-1, -2)).masked_fill(~mask, 0)

    dw = torch.matmul(gc, p0.to(dtype).transpose(-1, -2)).float()
    dp0 = torch.matmul(w.transpose(-1, -2), gc).float()
    dh = torch.matmul(gc, vc.transpose(-1, -2)).masked_fill(~mask, 0)
    dv = torch.matmul(history.transpose(-1, -2), gc).float()
    dw += torch.matmul(dh, ft).float()
    df = torch.matmul(dh.transpose(-1, -2), w).float()

    da = dw / l
    dl = -dw * a / l.square()
    ds = a * (da - (a * da).sum(dim=-1, keepdim=True))
    dx = ds / l
    dl += -ds * scores / l

    dxf = dx.to(dtype)
    dq = (torch.matmul(dxf, n0.to(dtype)) * scale).float()
    dn0 = (torch.matmul(dxf.transpose(-1, -2), qc) * scale).float()
    dqk = torch.matmul(dxf, ft.transpose(-1, -2)).masked_fill(~mask, 0)
    df += torch.matmul(qk.transpose(-1, -2), dxf).float()
    dq += (torch.matmul(dqk, kc) * scale).float()
    dk = (torch.matmul(dqk.transpose(-1, -2), qc) * scale).float()

    dl0 = dl.sum(dim=3)
    df += torch.flip(torch.cumsum(torch.flip(dl, dims=(3,)), dim=3), dims=(3,))
    dsk = dn0 * bl[..., None]
    dsv = dp0 * bl[..., None]
    dl0 += (dn0 * bsk).sum(-1) + (dp0 * bsv).sum(-1)
    return dq, dk, dv, df, dsk, dsv, dl0


def _state_route_backward(k, v, f, sk0, sv0, l0, gsk1, gsv1, gl1, local, gamma):
    """Reverse final state update and nonlinear route for one chunk."""
    dtype = k.dtype
    ft = f.to(dtype)
    n0, p0 = l0[..., None] * sk0, l0[..., None] * sv0
    l1 = l0 + f.sum(dim=2)
    nk1 = n0 + torch.matmul(ft.transpose(-1, -2), k).float()
    nv1 = p0 + torch.matmul(ft.transpose(-1, -2), v).float()
    sk1, sv1 = nk1 / l1[..., None], nv1 / l1[..., None]

    dnk = gsk1 / l1[..., None]
    dnv = gsv1 / l1[..., None]
    dl1 = gl1 - (gsk1 * sk1).sum(-1) / l1 - (gsv1 * sv1).sum(-1) / l1
    dq, dk, dv, df, dsk, dsv, dl0 = local
    dk = dk + torch.matmul(ft, dnk.to(dtype)).float()
    dv = dv + torch.matmul(ft, dnv.to(dtype)).float()
    df = df + dl1[:, :, None, :]
    df = df + torch.matmul(k, dnk.to(dtype).transpose(-1, -2)).float()
    df = df + torch.matmul(v, dnv.to(dtype).transpose(-1, -2)).float()
    dsk = dsk + dnk * l0[..., None]
    dsv = dsv + dnv * l0[..., None]
    dl0 = dl0 + dl1 + (dnk * sk0).sum(-1) + (dnv * sv0).sum(-1)

    dz = f * (df - (f * df).sum(dim=-1, keepdim=True))
    dk = dk + (torch.matmul(dz.to(dtype), sk0.to(dtype)) * gamma).float()
    dsk = dsk + (torch.matmul(dz.to(dtype).transpose(-1, -2), k) * gamma).float()
    return dq, dk, dv, dsk, dsv, dl0


@triton.jit
def _rsa_state_adj_kernel(
    ESK, ESV, EL, SSK, SSV, SL,
    GSK, GSV, GL, LDSK, LDSV, LDL,
    DNK, DNV, DL1,
    M: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
):
    i_m, i_bh = tl.program_id(0), tl.program_id(1)
    om = i_m * BM + tl.arange(0, BM)
    od = tl.arange(0, BD)
    mm, md = om < M, od < D
    p = (i_bh * M + om[:, None]) * D + od[None, :]
    pm = i_bh * M + om
    mask = mm[:, None] & md[None, :]
    esk = tl.load(ESK + p, mask=mask, other=0.0).to(tl.float32)
    esv = tl.load(ESV + p, mask=mask, other=0.0).to(tl.float32)
    el = tl.load(EL + pm, mask=mm, other=1.0).to(tl.float32)
    ssk = tl.load(SSK + p, mask=mask, other=0.0).to(tl.float32)
    ssv = tl.load(SSV + p, mask=mask, other=0.0).to(tl.float32)
    sl = tl.load(SL + pm, mask=mm, other=1.0).to(tl.float32)
    gsk = tl.load(GSK + p, mask=mask, other=0.0).to(tl.float32)
    gsv = tl.load(GSV + p, mask=mask, other=0.0).to(tl.float32)
    gl = tl.load(GL + pm, mask=mm, other=0.0).to(tl.float32)
    ldsk = tl.load(LDSK + p, mask=mask, other=0.0).to(tl.float32)
    ldsv = tl.load(LDSV + p, mask=mask, other=0.0).to(tl.float32)
    ldl = tl.load(LDL + pm, mask=mm, other=0.0).to(tl.float32)

    dnk = gsk / el[:, None]
    dnv = gsv / el[:, None]
    dl1 = gl - tl.sum(gsk * esk + gsv * esv, axis=1) / el
    pgsk = ldsk + sl[:, None] * dnk
    pgsv = ldsv + sl[:, None] * dnv
    pgl = ldl + dl1 + tl.sum(dnk * ssk + dnv * ssv, axis=1)
    tl.store(DNK + p, dnk, mask=mask)
    tl.store(DNV + p, dnv, mask=mask)
    tl.store(DL1 + pm, dl1, mask=mm)
    tl.store(GSK + p, pgsk, mask=mask)
    tl.store(GSV + p, pgsv, mask=mask)
    tl.store(GL + pm, pgl, mask=mm)


@triton.jit
def _rsa_df_dz_kernel(
    K, V, F, DNK, DNV, DL1, LDF, DZ,
    C: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BC: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
):
    i_c, i_bh = tl.program_id(0), tl.program_id(1)
    oc = i_c * BC + tl.arange(0, BC)
    om = tl.arange(0, BM)
    od = tl.arange(0, BD)
    mc, mm, md = oc < C, om < M, od < D
    k = tl.load(K + (i_bh * C + oc[:, None]) * D + od[None, :], mask=mc[:, None] & md[None, :], other=0.0)
    v = tl.load(V + (i_bh * C + oc[:, None]) * D + od[None, :], mask=mc[:, None] & md[None, :], other=0.0)
    dnk = tl.load(DNK + (i_bh * M + om[:, None]) * D + od[None, :], mask=mm[:, None] & md[None, :], other=0.0)
    dnv = tl.load(DNV + (i_bh * M + om[:, None]) * D + od[None, :], mask=mm[:, None] & md[None, :], other=0.0)
    df = tl.load(LDF + (i_bh * C + oc[:, None]) * M + om[None, :], mask=mc[:, None] & mm[None, :], other=0.0).to(tl.float32)
    dl1 = tl.load(DL1 + i_bh * M + om, mask=mm, other=0.0).to(tl.float32)
    df += dl1[None, :]
    df += tl.dot(k, tl.trans(dnk.to(k.dtype)), allow_tf32=False)
    df += tl.dot(v, tl.trans(dnv.to(v.dtype)), allow_tf32=False)
    f = tl.load(F + (i_bh * C + oc[:, None]) * M + om[None, :], mask=mc[:, None] & mm[None, :], other=0.0).to(tl.float32)
    center = tl.sum(f * df, axis=1)
    dz = f * (df - center[:, None])
    tl.store(DZ + (i_bh * C + oc[:, None]) * M + om[None, :], dz, mask=mc[:, None] & mm[None, :])


@triton.jit
def _rsa_token_grad_kernel(
    F, DZ, DNK, DNV, SSK, LDK, LDV,
    C: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BC: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
    GAMMA: tl.constexpr,
):
    i_c, i_d, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    oc = i_c * BC + tl.arange(0, BC)
    om = tl.arange(0, BM)
    od = i_d * BD + tl.arange(0, BD)
    mc, mm, md = oc < C, om < M, od < D
    f = tl.load(F + (i_bh * C + oc[:, None]) * M + om[None, :], mask=mc[:, None] & mm[None, :], other=0.0)
    dz = tl.load(DZ + (i_bh * C + oc[:, None]) * M + om[None, :], mask=mc[:, None] & mm[None, :], other=0.0)
    dnk = tl.load(DNK + (i_bh * M + om[:, None]) * D + od[None, :], mask=mm[:, None] & md[None, :], other=0.0)
    dnv = tl.load(DNV + (i_bh * M + om[:, None]) * D + od[None, :], mask=mm[:, None] & md[None, :], other=0.0)
    ssk = tl.load(SSK + (i_bh * M + om[:, None]) * D + od[None, :], mask=mm[:, None] & md[None, :], other=0.0)
    p = (i_bh * C + oc[:, None]) * D + od[None, :]
    dk = tl.load(LDK + p, mask=mc[:, None] & md[None, :], other=0.0).to(tl.float32)
    dv = tl.load(LDV + p, mask=mc[:, None] & md[None, :], other=0.0).to(tl.float32)
    dk += tl.dot(f.to(dnk.dtype), dnk, allow_tf32=False)
    dk += GAMMA * tl.dot(dz.to(ssk.dtype), ssk, allow_tf32=False)
    dv += tl.dot(f.to(dnv.dtype), dnv, allow_tf32=False)
    tl.store(LDK + p, dk, mask=mc[:, None] & md[None, :])
    tl.store(LDV + p, dv, mask=mc[:, None] & md[None, :])


@triton.jit
def _rsa_route_state_grad_kernel(
    K, DZ, GSK,
    C: tl.constexpr, M: tl.constexpr, D: tl.constexpr,
    BC: tl.constexpr, BM: tl.constexpr, BD: tl.constexpr,
    GAMMA: tl.constexpr,
):
    i_m, i_d, i_bh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    oc = tl.arange(0, BC)
    om = i_m * BM + tl.arange(0, BM)
    od = i_d * BD + tl.arange(0, BD)
    mc, mm, md = oc < C, om < M, od < D
    dz = tl.load(DZ + (i_bh * C + oc[:, None]) * M + om[None, :], mask=mc[:, None] & mm[None, :], other=0.0)
    k = tl.load(K + (i_bh * C + oc[:, None]) * D + od[None, :], mask=mc[:, None] & md[None, :], other=0.0)
    p = (i_bh * M + om[:, None]) * D + od[None, :]
    gsk = tl.load(GSK + p, mask=mm[:, None] & md[None, :], other=0.0).to(tl.float32)
    gsk += GAMMA * tl.dot(tl.trans(dz.to(k.dtype)), k, allow_tf32=False)
    tl.store(GSK + p, gsk, mask=mm[:, None] & md[None, :])


def _state_route_backward_triton(k, v, f, sk0, sv0, l0, esk, esv, el, gsk, gsv, gl, local, gamma):
    dq, dk, dv, df, dsk, dsv, dl = local
    bh, c, d = k.shape[0] * k.shape[1], k.shape[2], k.shape[3]
    m = f.shape[-1]
    dnk = torch.empty_like(sk0)
    dnv = torch.empty_like(sv0)
    dl1 = torch.empty_like(l0)
    dz = torch.empty_like(f)
    bm, bd, bc = 16, 32, 16
    _rsa_state_adj_kernel[(triton.cdiv(m, bm), bh)](
        esk, esv, el, sk0, sv0, l0, gsk, gsv, gl, dsk, dsv, dl, dnk, dnv, dl1,
        M=m, D=d, BM=bm, BD=triton.next_power_of_2(d), num_warps=8,
    )
    _rsa_df_dz_kernel[(triton.cdiv(c, bc), bh)](
        k, v, f, dnk, dnv, dl1, df, dz,
        C=c, M=m, D=d, BC=bc, BM=triton.next_power_of_2(m), BD=triton.next_power_of_2(d), num_warps=8,
    )
    _rsa_token_grad_kernel[(triton.cdiv(c, bc), triton.cdiv(d, bd), bh)](
        f, dz, dnk, dnv, sk0, dk, dv,
        C=c, M=m, D=d, BC=bc, BM=triton.next_power_of_2(m), BD=bd,
        GAMMA=float(gamma), num_warps=4,
    )
    _rsa_route_state_grad_kernel[(triton.cdiv(m, bm), triton.cdiv(d, bd), bh)](
        k, dz, gsk,
        C=c, M=m, D=d, BC=triton.next_power_of_2(c), BM=bm, BD=bd,
        GAMMA=float(gamma), num_warps=4,
    )
    return dq, dk, dv, gsk, gsv, gl


class _TrueChunkwiseRSAFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sk0, sv0, l0, chunk_size, routing_beta, routing_scale, output_scale, route_grad_scale):
        chunk_size = int(chunk_size)
        gamma = float(routing_beta) * float(routing_scale)
        out, sk, sv, l, f_tape, bsk, bsv, bl = _forward_triton_chunked(
            q, k, v, sk0, sv0, l0, chunk_size, gamma, float(output_scale)
        )
        ctx.save_for_backward(q, k, v, f_tape, bsk, bsv, bl, sk, sv, l)
        ctx.chunk_size = chunk_size
        ctx.routing_beta = float(routing_beta)
        ctx.routing_scale = float(routing_scale)
        ctx.output_scale = float(output_scale)
        ctx.route_grad_scale = float(route_grad_scale)
        return out, sk, sv, l

    @staticmethod
    def backward(ctx, go, gsk, gsv, gl):
        q, k, v, f_tape, bsk, bsv, bl, final_sk, final_sv, final_l = ctx.saved_tensors
        b, h, t, d = q.shape
        m = f_tape.shape[-1]
        gsk = torch.zeros((b, h, m, d), device=q.device) if gsk is None else gsk.float()
        gsv = torch.zeros_like(gsk) if gsv is None else gsv.float()
        gl = torch.zeros((b, h, m), device=q.device) if gl is None else gl.float()
        if go is None:
            go = torch.zeros_like(q)
        nchunks = bsk.shape[0]
        gamma = ctx.routing_beta * ctx.routing_scale
        if t % ctx.chunk_size:
            dq = torch.empty((b, h, t, d), device=q.device, dtype=torch.float32)
            dk, dv = torch.empty_like(dq), torch.empty_like(dq)
            for cid in range(nchunks - 1, -1, -1):
                start = cid * ctx.chunk_size
                c = min(ctx.chunk_size, t - start)
                sl = slice(start, start + c)
                dq[:, :, sl], dk[:, :, sl], dv[:, :, sl], gsk, gsv, gl = _backward_fixed_routes(
                    q[:, :, sl], k[:, :, sl], v[:, :, sl], f_tape[:, :, sl],
                    bsk[cid], bsv[cid], bl[cid], go[:, :, sl], gsk, gsv, gl,
                    ctx.output_scale, gamma * ctx.route_grad_scale,
                )
            return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), gsk, gsv, gl, None, None, None, None, None
        local = _output_backward_batched(
            q, k, v, f_tape, bsk, bsv, bl, go,
            ctx.chunk_size, ctx.output_scale,
        )
        ldq, ldk, ldv, ldf, ldsk, ldsv, ldl = local
        for cid in range(nchunks - 1, -1, -1):
            start = cid * ctx.chunk_size
            c = min(ctx.chunk_size, t - start)
            sl = slice(start, start + c)
            esk = bsk[cid + 1] if cid + 1 < nchunks else final_sk
            esv = bsv[cid + 1] if cid + 1 < nchunks else final_sv
            el = bl[cid + 1] if cid + 1 < nchunks else final_l
            grads = _state_route_backward_triton(
                k[:, :, sl].contiguous(), v[:, :, sl].contiguous(), f_tape[:, :, sl].contiguous(),
                bsk[cid], bsv[cid], bl[cid], esk, esv, el, gsk, gsv, gl,
                (ldq[cid], ldk[cid], ldv[cid], ldf[cid], ldsk[cid], ldsv[cid], ldl[cid]),
                gamma * ctx.route_grad_scale,
            )
            ldq[cid], ldk[cid], ldv[cid], gsk, gsv, gl = grads
        dq = ldq.permute(1, 2, 0, 3, 4).reshape(b, h, t, d)
        dk = ldk.permute(1, 2, 0, 3, 4).reshape(b, h, t, d)
        dv = ldv.permute(1, 2, 0, 3, 4).reshape(b, h, t, d)
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), gsk, gsv, gl, None, None, None, None, None


def triton_true_chunkwise_rsa(
    q, k, v, sk0, sv0=None, l0=None, *, chunk_size=32,
    routing_beta=1.0, routing_scale=None, output_scale=None, route_grad_scale=1.0,
):
    """Current-state-query RSA with a custom Triton route and manual BPTT."""
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q/k/v must have matching [B,H,T,D] shapes")
    b, h, _, d = q.shape
    sv0 = sk0 if sv0 is None else sv0
    if l0 is None:
        l0 = torch.ones((b, h, sk0.shape[-2]), device=q.device, dtype=torch.float32)
    routing_scale = d ** -0.5 if routing_scale is None else routing_scale
    output_scale = d ** -0.5 if output_scale is None else output_scale
    out, sk, sv, l = _TrueChunkwiseRSAFn.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), sk0.contiguous(), sv0.contiguous(), l0.contiguous(),
        int(chunk_size), float(routing_beta), float(routing_scale), float(output_scale),
        float(route_grad_scale),
    )
    return out, RSAState(sk, sv, l)


__all__ = ["RSAState", "triton_true_chunkwise_rsa"]
