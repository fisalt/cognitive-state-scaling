import argparse
import copy
import time

import torch
import torch.nn.functional as F

from multi_level_two_stage_delta_attention_fused_dev import MultiLevelTwoStageDeltaAttention


def metric(a, b):
    a, b = a.float(), b.float()
    return {
        "max": (a-b).abs().max().item(),
        "rel": ((a-b).norm()/b.norm().clamp_min(1e-12)).item(),
        "cos": F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
    }


def make_pair(heads=2, d=32, slots=64):
    torch.manual_seed(31)
    reference = MultiLevelTwoStageDeltaAttention(
        head_dim=d, num_heads=heads, num_kv_heads=heads,
        levels=4, slot_sizes=(slots,)*4, mode="gated",
        bridge="softmax", execution="unrolled",
        control_grad_scale=1.0, state_grad_scale=1.0,
    ).cuda().to(torch.bfloat16)
    fused = copy.deepcopy(reference)
    fused.execution = "fused"
    return reference, fused


def correctness(length):
    reference, fused = make_pair()
    b, h, d = 1, 2, 32
    q0 = torch.randn(b, h, length, d, device="cuda", dtype=torch.bfloat16)
    k0 = torch.randn_like(q0)
    v0 = torch.randn_like(q0)
    qr, kr, vr = [x.detach().clone().requires_grad_() for x in (q0,k0,v0)]
    qf, kf, vf = [x.detach().clone().requires_grad_() for x in (q0,k0,v0)]
    out_r, state_r = reference(qr, kr, vr, output_final_state=True)
    out_f, state_f = fused(qf, kf, vf, output_final_state=True)
    print("integration output", metric(out_f, out_r))
    for level in range(4):
        print(" state", level, "inner", metric(state_f.inner[level], state_r.inner[level]),
              "outer", metric(state_f.outer[level], state_r.outer[level]))
    grad = torch.randn_like(out_r)
    (out_r.float()*grad.float()).sum().backward()
    (out_f.float()*grad.float()).sum().backward()
    print(" input dq", metric(qf.grad, qr.grad), "dk", metric(kf.grad, kr.grad),
          "dv", metric(vf.grad, vr.grad))
    ref_params = dict(reference.named_parameters())
    fused_params = dict(fused.named_parameters())
    worst = []
    for name, rp in ref_params.items():
        fp = fused_params[name]
        if rp.grad is None and fp.grad is None:
            continue
        if rp.grad is None or fp.grad is None:
            raise AssertionError(f"gradient presence mismatch: {name}")
        m = metric(fp.grad, rp.grad)
        worst.append((m["cos"], m["rel"], name))
        if not torch.isfinite(fp.grad).all():
            raise AssertionError(f"nonfinite fused grad: {name}")
    print("worst parameter gradients")
    for row in sorted(worst)[:12]:
        print(" ", row)


def benchmark(length, heads, d, iters):
    reference, fused = make_pair(heads=heads, d=d)
    q = torch.randn(1, heads, length, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    def clear(module):
        for p in module.parameters():
            p.grad = None

    def run(module, backward):
        qq, kk, vv = [x.detach().requires_grad_(backward) for x in (q,k,v)]
        out, _ = module(qq, kk, vv)
        if backward:
            out.float().square().mean().backward()

    for module in (reference, fused):
        run(module, False)
    torch.cuda.synchronize()
    for backward in (False, True):
        values = {}
        for name, module in (("unfused", reference), ("fused", fused)):
            for _ in range(2):
                clear(module); run(module, backward)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(iters):
                clear(module); run(module, backward)
            torch.cuda.synchronize()
            values[name] = (time.perf_counter()-start)*1e3/iters
        print("integration benchmark", "fwd+bwd" if backward else "fwd", values,
              "speedup", values["unfused"]/values["fused"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--skip-correctness", action="store_true")
    p.add_argument("--bench-length", type=int, default=512)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()
    if not args.skip_correctness:
        correctness(args.length)
    if args.benchmark:
        benchmark(args.bench_length, args.heads, args.dim, args.iters)


if __name__ == "__main__":
    main()
