"""Full continuous causal reference. Native Qwen3 rotation on both Q and K before K is cast to E4M3FN."""
import os
import sys
import json
import math
import datetime
import time
from pathlib import Path
import torch
import numpy as np
import torch.distributed as dist
from flash_attn import flash_attn_func
from teacher import rms, weights, finish, get, tokens, root

N = int(sys.argv[1])
BS = 125_000
D = Path(os.environ["CAPTURE_DIR"]).resolve() / str(N)
CFG = json.loads((root / "config.json").read_text())
assert (
    CFG["rope_theta"] == 1.0e6
    and CFG.get("rope_scaling") is None
    and CFG["head_dim"] == 128
)


def rot(x, start):
    a = torch.arange(start, start + len(x), device=x.device, dtype=torch.long).float()
    freq = 1.0 / (
        CFG["rope_theta"] ** (torch.arange(0, 128, 2, device=x.device).float() / 128)
    )
    pos = a[:, None] * freq[None, :]
    phase = torch.cat((pos, pos), 1)[:, None, :]
    left, right = x.chunk(2, dim=-1)
    return x * phase.cos().to(x.dtype) + torch.cat(
        (-right, left), dim=-1
    ) * phase.sin().to(x.dtype)


def save(p, data):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(p)


def barrier(r):
    dist.barrier(device_ids=[r])


def visible_last(q, k, v, o):
    # Independent FP64 verification for all four heads on the full prefix.
    q = q[-1].double()
    m = torch.full((4,), -torch.inf, device="cuda", dtype=torch.float64)
    a = torch.zeros((4, 128), dtype=q.dtype, device=q.device)
    z = torch.zeros_like(m)
    for i in range(0, len(k), 65536):
        s = (q @ k[i : i + 65536, 0].double().T) / math.sqrt(128)
        top = torch.maximum(m, s.max(1).values)
        d = (m - top).exp()
        w = (s - top[:, None]).exp()
        a = a * d[:, None] + w @ v[i : i + 65536, 0].double()
        z = z * d + w.sum(1)
        m = top
    err = (o[-1].double() - a / z[:, None]).norm(dim=1) / (a / z[:, None]).norm(
        dim=1
    ).clamp_min(1.0e-25)
    return err.tolist()


def tiled(q, k, v, ks=None):
    ks = ks or 2 * BS
    n = len(k)
    acc = None
    L = None
    assert ks % len(q) == 0 or n % ks == 0
    for a in range(0, n, ks):
        b = min(n, a + ks)
        assert b == n or b <= n - len(q)
        o, lse, _ = flash_attn_func(
            q[None], k[None, a:b], v[None, a:b], causal=(b == n), return_attn_probs=True
        )
        h = lse[0].T.float().contiguous().unsqueeze(2)
        if acc is None:
            acc = o[0].float()
            L = h
        else:
            acc += torch.sigmoid(h - L) * (o[0].float() - acc)
            L = torch.logaddexp(h, L)
    return acc.bfloat16().contiguous()


@torch.inference_mode()
def run(begin, end):
    assert N in (1000000, 10000000) and 1 <= begin <= end <= 4
    r = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(r)
    torch.set_num_threads(1)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=45))
    assert dist.get_world_size() == 8 and N % BS == 0 and BS % 8 == 0
    if r == 0:
        D.mkdir(exist_ok=False)
    barrier(r)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.monotonic()

    def progress(L, rows, phase):
        if r == 0:
            note = dict(
                layer=L,
                rows=rows,
                phase=phase,
                wall=time.time(),
                total=round(time.monotonic() - start, 2),
                elapsed=round(time.monotonic() - t, 2),
            )
            print(note, flush=True)
            save(f"run{N}_progress.json", note)

    for L in range(begin, end + 1):
        t = time.monotonic()
        barrier(r)
        W = weights(L - 1)
        src = D / f"l{L-1}.bf16"
        if L == 1:
            x = get("embed_tokens")
            ids = tokens(0, N)
        else:
            assert src.stat().st_size == N * 5120
            x = np.memmap(src, dtype="u2", mode="r", shape=(N, 2560))

        def copy(a, b):
            if L == 1:
                return x[ids[a:b]]
            return torch.from_numpy(x[a:b].copy()).view(torch.bfloat16).cuda()

        def query(y, offset):
            f = rms(y, W[0])
            return rot(
                rms((f @ W[1][r * 512 : (r + 1) * 512].T).view(-1, 4, 128), W[4]),
                offset,
            )

        K = torch.empty((N, 1, 128), device="cuda", dtype=torch.bfloat16)
        V = torch.empty_like(K)
        s = slice(r * 128, (r + 1) * 128)
        fp = D / f"h{L:02d}_{r}.bin"
        with fp.with_suffix(".tmp").open("wb") as f:
            for a in range(0, N, BS):
                b = a + BS
                y = copy(a, b)
                h = rms(y, W[0])
                K[a:b] = rot(rms((h @ W[2][s].T).view(-1, 1, 128), W[5]), a)
                V[a:b] = (h @ W[3][s].T).view(-1, 1, 128)
                raw = torch.cat((K[a:b], V[a:b]), dim=-1)
                assert raw.abs().max() <= 448
                raw.to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().tofile(f)
                for n in (65536, 500000, 1000000):
                    if a < n <= b:
                        query(y, a)[n - a - 1].double().cpu().numpy().tofile(
                            D / f"extraQ{L:02d}_{r}_{n}.bin"
                        )
                if b == N:
                    query(y, a)[-32:].double().cpu().numpy().tofile(
                        D / f"last{L:02d}_{r}.bin"
                    )
                del raw, h, y
        fp.with_suffix(".tmp").replace(fp)
        barrier(r)
        if r == 0:
            (D / f"h{L:02d}.ready").touch()
        progress(L, 0, "projected")
        if L < end:
            endq = query(copy(N - 128, N), N - 128)
            preflight = visible_last(endq, K, V, tiled(endq, K, V, ks=2 * BS))
            print("split terminal check", L, r, preflight, flush=True)
            assert max(preflight) < 0.025, (L, r, "preflight", preflight)
        check = []
        if L < end:
            dst = D / f"l{L}.tmp"
            if r == 0:
                with dst.open("wb") as f:
                    f.truncate(N * 5120)
            barrier(r)
            new = np.memmap(dst, mode="r+", dtype="u2", shape=(N, 2560))
            for a in range(0, N, BS):
                b = a + BS
                y = copy(a, b)
                q = query(y, a)
                # Bottom-right aligned causal mask includes all earlier keys.
                out = tiled(q, K[:b], V[:b])
                if b in (BS, 1000000, 5000000, N):
                    err = visible_last(q, K[:b], V[:b], out)
                    check.append([b, err])
                    assert max(err) < 0.025, (L, r, b, err)
                buf = torch.empty_like(out)
                dist.all_to_all_single(buf, out)
                z = (
                    buf.view(8, BS // 8, 4, 128)
                    .transpose(0, 1)
                    .reshape(BS // 8, 32, 128)
                )
                i = r * (BS // 8)
                xn = finish(y[i : i + BS // 8], z, W)
                assert torch.isfinite(xn).all()
                new[a + i : a + i + BS // 8] = xn.view(torch.uint16).cpu().numpy()
                del out, q, xn, y, z, buf
                if b % 500000 == 0 or b == BS:
                    progress(L, b, "full causal")
            del new
            barrier(r)
            if r == 0:
                dst.replace(D / f"l{L}.bf16")
        del x, K, V, W
        barrier(r)
        save(
            f"run{N}_check_l{L:02d}_g{r}.json",
            dict(
                layer=L,
                group=r,
                length=N,
                checks=check,
                seconds=time.monotonic() - t,
                peak=torch.cuda.max_memory_allocated(),
            ),
        )
        if r == 0:
            assert src.parent == D and not src.is_symlink()
            if L > 1:
                src.unlink()
            assert D.resolve() == Path(os.environ["CAPTURE_DIR"]).resolve() / str(N)
            (D / f"{L}.ok").touch()
            progress(L, N, "complete")
        barrier(r)
    dist.destroy_process_group()


if __name__ == "__main__":
    run(1, int(sys.argv[2]))
