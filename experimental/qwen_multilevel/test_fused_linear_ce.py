#!/usr/bin/env python3
import torch
import torch.nn.functional as F

from fla.modules import FusedLinearCrossEntropyLoss


torch.manual_seed(7)
x0 = torch.randn(2, 17, 32, device="cuda", dtype=torch.bfloat16)
w0 = torch.randn(96, 32, device="cuda", dtype=torch.bfloat16)
target = torch.randint(0, 96, (2, 17), device="cuda")
target[0, -3:] = -100
x1, w1 = x0.clone().requires_grad_(), w0.clone().requires_grad_()
x2, w2 = x0.clone().requires_grad_(), w0.clone().requires_grad_()

fused = FusedLinearCrossEntropyLoss(num_chunks=4)(x1, target, w1)
reference = F.cross_entropy(
    (x2 @ w2.T).float().reshape(-1, 96),
    target.reshape(-1),
    ignore_index=-100,
)
fused.backward()
reference.backward()

print("loss", float(fused), float(reference), "abs", float((fused - reference).abs()))
print("dx_max", float((x1.grad.float() - x2.grad.float()).abs().max()))
print("dw_max", float((w1.grad.float() - w2.grad.float()).abs().max()))
print("finite", bool(torch.isfinite(x1.grad).all() and torch.isfinite(w1.grad).all()))
