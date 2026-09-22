import argparse
import copy
import time

import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


def timed(fn, warmup, iters):
    samples = []
    for i in range(warmup + iters):
        torch.cuda.synchronize(); start = time.perf_counter()
        loss = fn(); loss.backward()
        torch.cuda.synchronize()
        if i >= warmup: samples.append(1000*(time.perf_counter()-start))
    return sum(samples)/len(samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=8192)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--iters", type=int, default=3)
    args = p.parse_args()
    b,h,t,d = 1,args.heads,args.seq_len,args.dim
    dtype,device = torch.bfloat16,"cuda"
    base = [torch.randn(b,h,t,d,device=device,dtype=dtype) for _ in range(3)]
    qt,kt,vt = [x.transpose(1,2).contiguous() for x in base]
    beta = torch.full((b,t,h),0.1,device=device,dtype=dtype)
    g = torch.full((b,t,h),-0.01,device=device)
    loop = MultiLevelTwoStageDeltaAttention(
        d,h,levels=args.levels,slot_sizes=args.slots,execution="loop").cuda().to(dtype)
    unrolled = copy.deepcopy(loop); unrolled.execution = "unrolled"
    fused = copy.deepcopy(loop); fused.execution = "fused"

    def one_gdn():
        xs = [x.detach().requires_grad_(True) for x in (qt,kt,vt)]
        out,_ = chunk_gated_delta_rule(
            *xs,g.detach().requires_grad_(True),beta.detach().requires_grad_(True),
            scale=1.0,output_final_state=False,use_qk_l2norm_in_kernel=True)
        return out.float().square().mean()

    def run(module):
        module.zero_grad(set_to_none=True)
        xs = [x.detach().requires_grad_(True) for x in base]
        out,_ = module(*xs)
        return out.float().square().mean()

    one = timed(one_gdn,1,args.iters)
    loop_ms = timed(lambda: run(loop),1,args.iters)
    unrolled_ms = timed(lambda: run(unrolled),1,args.iters)
    fused_ms = timed(lambda: run(fused),1,args.iters)
    print(f"B={b} T={t} H={h} D={d} M={args.slots} L={args.levels} fwd+bwd")
    print(f"FLA one GDN       {one:.3f} ms")
    print(f"multi Python loop {loop_ms:.3f} ms ({loop_ms/one:.2f}x)")
    print(f"multi unrolled    {unrolled_ms:.3f} ms ({unrolled_ms/one:.2f}x)")
    print(f"unroll speedup    {loop_ms/unrolled_ms:.4f}x")
    print(f"chunkwise fused   {fused_ms:.3f} ms ({fused_ms/one:.2f}x)")
    print(f"serial/fused      {unrolled_ms/fused_ms:.4f}x")


if __name__ == "__main__": main()
