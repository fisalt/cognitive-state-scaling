import copy
import argparse
import torch
import torch.nn.functional as F
from safetensors import safe_open
from multi_level_two_stage_delta_attention_phase2_dev import MultiLevelTwoStageDeltaAttention

CKPT='/home/wangning/rsa2_qwen3/MultiLevel4_TwoStageGatedDelta_HasQ_FusedBridgeControls_DirectSlot_StableGate_RoPE_qwen3_4B_8k_CPT/checkpoint-1700/adapter_model.safetensors'

def metric(a,b):
    a,b=a.float(),b.float();return {'max':(a-b).abs().max().item(),'rel':((a-b).norm()/b.norm().clamp_min(1e-12)).item(),'cos':F.cosine_similarity(a.flatten(),b.flatten(),dim=0).item()}

def load_layer0(module):
    own=module.state_dict();found={};marker='model.layers.0.self_attn.multi_delta.'
    with safe_open(CKPT,framework='pt',device='cpu') as f:
        for k in f.keys():
            if marker not in k:continue
            name=k.split(marker,1)[1]
            # PEFT may retain a base_layer component in some linear names.
            name=name.replace('.base_layer.','.')
            if name in own and tuple(f.get_slice(k).get_shape())==tuple(own[name].shape):
                found[name]=f.get_tensor(k)
    missing,unexpected=module.load_state_dict(found,strict=False)
    print('loaded',len(found),'of',len(own),'sample',list(found)[:8],'unexpected',unexpected)
    print('missing trainable',len([x for x in missing if x in dict(module.named_parameters())]))

def clear(m):
    for p in m.parameters():p.grad=None

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('dual','residual','both'),default='both');ap.add_argument('--length',type=int,default=128);args=ap.parse_args()
    torch.manual_seed(43);B,T,H,D,M=1,args.length,32,128,64
    r=MultiLevelTwoStageDeltaAttention(head_dim=D,num_heads=H,num_kv_heads=8,levels=4,slot_sizes=(M,)*4,mode='gated',bridge='softmax',execution='fused',control_grad_scale=1.,state_grad_scale=1.).cuda().to(torch.bfloat16)
    load_layer0(r);r.phase2_enabled=False;f=copy.deepcopy(r);f.phase2_enabled=True
    f.phase2_dual_enabled=args.mode in ('dual','both')
    f.phase2_residual_enabled=args.mode in ('residual','both')
    print('mode',args.mode)
    warm=torch.randn(B,H,T,D,device='cuda',dtype=torch.bfloat16)
    for m in (r,f):
        q,k,v=[warm.detach().clone().requires_grad_() for _ in range(3)]
        y,_=m(q,k,v);y.float().square().mean().backward();clear(m)
    q0=torch.randn(B,H,T,D,device='cuda',dtype=torch.bfloat16);k0=torch.randn_like(q0);v0=torch.randn_like(q0)
    qr,kr,vr=[x.detach().clone().requires_grad_() for x in (q0,k0,v0)];qf,kf,vf=[x.detach().clone().requires_grad_() for x in (q0,k0,v0)]
    yr,_=r(qr,kr,vr);yf,_=f(qf,kf,vf);print('out',metric(yf,yr))
    w=torch.randn_like(yr)*.01;(yr.float()*w.float()).sum().backward();(yf.float()*w.float()).sum().backward()
    print('input',metric(qf.grad,qr.grad),metric(kf.grad,kr.grad),metric(vf.grad,vr.grad))
    worst=[];fp=dict(f.named_parameters())
    for n,p in r.named_parameters():
        if p.grad is None and fp[n].grad is None:continue
        z=metric(fp[n].grad,p.grad);worst.append((z['cos'],z['rel'],n))
    print('worst');[print(x) for x in sorted(worst)[:20]]
if __name__=='__main__':main()
