import argparse
import statistics
import time

import torch

from chunk_gdn_transpose_v2 import chunk_gdn_transpose_g
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from fused_hasq_bridge import fused_hasq_bridge
from fused_two_stage_gdn import fused_two_stage_gdn
from test_fused_two_stage_gdn import make_inputs


def baseline(xs, prevs, crosses):
    q,k,slot,value,gi,bi,go,bo,hi,ho,up,down,wrs,wqs=xs
    inner,_=chunk_gdn_transpose_g(q,k,slot,gi,bi.to(q.dtype),initial_state=hi,
        output_final_state=False,scale=1.,use_qk_l2norm_in_kernel=True)
    route,oq=fused_hasq_bridge(inner,q,up,down,wrs,wqs,prevs,crosses,
        temperature=1.,residual_scale=.01,query_scale=1/16,
        cross_grad_scale=.1,route_parameter_grad_scale=.1)
    out,_=chunk_gated_delta_rule(oq,slot,value,go,bo.to(q.dtype),initial_state=ho,
        output_final_state=False,scale=1.,use_qk_l2norm_in_kernel=True)
    return out,route


def fused(xs, prevs, crosses):
    q,k,slot,value,gi,bi,go,bo,hi,ho,up,down,wrs,wqs=xs
    out,route,_,_=fused_two_stage_gdn(q,k,slot,value,gi,bi.to(q.dtype),go,
        bo.to(q.dtype),hi,ho,up,down,wrs,wqs,prevs,crosses,
        temperature=1.,residual_scale=.01,query_scale=1/16,
        cross_grad_scale=.1,route_parameter_grad_scale=.1,
        output_final_state=False)
    return out,route


def bench(fn, backward, xs, prevs, crosses, warmup, iters):
    allx=xs+prevs+crosses
    vals=[]
    for i in range(warmup+iters):
        for x in allx:
            x.grad=None
        torch.cuda.synchronize()
        t0=time.perf_counter()
        if backward:
            o,r=fn(xs,prevs,crosses)
            (o.float().square().mean()+r.float().square().mean()).backward()
        else:
            with torch.no_grad(): fn(xs,prevs,crosses)
        torch.cuda.synchronize()
        if i>=warmup: vals.append((time.perf_counter()-t0)*1000)
    return statistics.median(vals)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--length',type=int,default=1024)
    ap.add_argument('--heads',type=int,default=8)
    ap.add_argument('--dim',type=int,default=128)
    ap.add_argument('--slots',type=int,default=64)
    ap.add_argument('--nprev',type=int,default=3)
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--iters',type=int,default=5)
    a=ap.parse_args(); torch.manual_seed(11)
    xs,p,c=make_inputs(1,a.length,a.heads,a.dim,a.slots,a.nprev,'cuda')
    # Compile/autotune every forward and backward path before measurement.
    for fn in (baseline,fused):
        o,r=fn(xs,p,c); (o.float().mean()+r.float().mean()).backward()
        for x in xs+p+c: x.grad=None
    for backward in (False,True):
        tb=bench(baseline,backward,xs,p,c,a.warmup,a.iters)
        tf=bench(fused,backward,xs,p,c,a.warmup,a.iters)
        print('fwd+bwd' if backward else 'fwd',{'baseline_ms':tb,'fused_ms':tf,
              'speedup':tb/tf})


if __name__=='__main__': main()
