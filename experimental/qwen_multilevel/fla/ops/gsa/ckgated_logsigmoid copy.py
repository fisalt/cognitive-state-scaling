import torch
import triton
import triton.language as tl

# ========== 数值稳定的 logsigmoid ==========
@triton.jit
def stable_logsigmoid(x):
    # logsigmoid(x) = -softplus(-x)
    # 对于大负数，softplus(-x) ≈ -x，所以 logsigmoid ≈ x（有限值）
    # 对于大正数，softplus(-x) ≈ exp(-x) 很小，logsigmoid ≈ -exp(-x) 接近 0
    return -tl.math.log(1.0 + tl.exp(-x))

# ========== 前向内核（使用稳定 logsigmoid）==========
@triton.jit
def center_att_fwd_kernel(
    K_ptr, C_ptr, Outs_ptr, Outg_ptr,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_ch, stride_cn, stride_cd,
    stride_ob, stride_oh, stride_os, stride_on,
    B, H, S, D, N, G,
    decay_scale,
    BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bh = tl.program_id(1)
    
    batch_idx = pid_bh // H
    head_idx = pid_bh % H
    head_idx_c = head_idx // G

    off_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    off_n = tl.arange(0, BLOCK_N)
    off_d = tl.arange(0, BLOCK_D)

    # 加载 K
    k_ptrs = K_ptr + batch_idx * stride_kb + head_idx * stride_kh + off_s[:, None] * stride_ks + off_d[None, :] * stride_kd
    k = tl.load(k_ptrs, mask=(off_s[:, None] < S) & (off_d[None, :] < D), other=0.0).to(tl.float32)

    # 加载 Center（共享的）
    c_ptrs = C_ptr + head_idx_c * stride_ch + off_n[:, None] * stride_cn + off_d[None, :] * stride_cd
    c = tl.load(c_ptrs, mask=(off_n[:, None] < N) & (off_d[None, :] < D), other=0.0).to(tl.float32)

    # x = K @ C^T  -> [BLOCK_S, BLOCK_N]
    x = tl.dot(k, tl.trans(c))
    
    # ck = logsigmoid(x) / scale
    ck = stable_logsigmoid(x) / decay_scale
    ckw = 1.0 - tl.exp(ck)   # 注意：当 ck 为负大数时，exp(ck) 下溢为 0，ckw=1，合理

    # 存储 ckw
    outs_ptrs = Outs_ptr + batch_idx * stride_ob + head_idx * stride_oh + off_s[:, None] * stride_os + off_n[None, :] * stride_on
    tl.store(outs_ptrs, ckw.to(Outs_ptr.dtype.element_ty), mask=(off_s[:, None] < S) & (off_n[None, :] < N))
    outg_ptr = Outg_ptr + batch_idx * stride_ob + head_idx * stride_oh + off_s[:, None] * stride_os + off_n[None, :] * stride_on
    tl.store(outg_ptr, ck.to(Outg_ptr.dtype.element_ty), mask=(off_s[:, None] < S) & (off_n[None, :] < N))

# ========== 反向内核（使用稳定 logsigmoid）==========
@triton.jit
def center_att_bwd_kernel2(
    dOut_ptr, K_ptr, C_ptr, dK_ptr, dC_temp_ptr,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_ch, stride_cn, stride_cd,
    stride_ob, stride_oh, stride_os, stride_on,
    B, H, S, D, N, G,
    decay_scale,
    BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)  # 每个线程块处理一个 head
    batch_idx = pid_bh // H
    head_idx = pid_bh % H
    head_idx_c = head_idx // G

    off_n = tl.arange(0, BLOCK_N)
    off_d = tl.arange(0, BLOCK_D)

    # 加载 Center（共享）
    c_ptrs = C_ptr + head_idx_c * stride_ch + off_n[:, None] * stride_cn + off_d[None, :] * stride_cd
    c = tl.load(c_ptrs, mask=(off_n[:, None] < N) & (off_d[None, :] < D), other=0.0).to(tl.float32)

    # 累加器 for dC（当前 head）
    acc_dc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    # 遍历整个 S 维度
    for s_offset in range(0, S, BLOCK_S):
        off_s = s_offset + tl.arange(0, BLOCK_S)
        mask_s = off_s[:, None] < S

        # 加载 K 和 dOut
        k_ptrs = K_ptr + batch_idx * stride_kb + head_idx * stride_kh + off_s[:, None] * stride_ks + off_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=mask_s & (off_d[None, :] < D), other=0.0).to(tl.float32)

        dout_ptrs = dOut_ptr + batch_idx * stride_ob + head_idx * stride_oh + off_s[:, None] * stride_os + off_n[None, :] * stride_on
        dout = tl.load(dout_ptrs, mask=mask_s & (off_n[None, :] < N), other=0.0).to(tl.float32)

        # 重计算前向：x = K @ C^T
        x = tl.dot(k, tl.trans(c))
        # 稳定 logsigmoid
        ls = stable_logsigmoid(x)                # logsigmoid(x)
        y = ls / decay_scale                     # ck
        sig_x = tl.sigmoid(x)                    # σ(x)
        # dy/dx = (1/scale) * σ(-x) = (1/scale) * (1 - σ(x))
        dydx = (1.0 / decay_scale) * (1.0 - sig_x)
        # dL/dy = dOut * (-exp(y))  因为 z = 1 - exp(y), dz/dy = -exp(y)
        dldy = dout * (-tl.exp(y))
        # dL/dx = dL/dy * dy/dx
        dx = dldy * dydx

        # 计算 dK（局部）
        dk = tl.dot(dx.to(c.dtype), c)
        dk_ptrs = dK_ptr + batch_idx * stride_kb + head_idx * stride_kh + off_s[:, None] * stride_ks + off_d[None, :] * stride_kd
        tl.store(dk_ptrs, dk.to(dK_ptr.dtype.element_ty), mask=mask_s & (off_d[None, :] < D))

        # 累加 dC: dC += dx^T @ K
        acc_dc += tl.dot(tl.trans(dx.to(k.dtype)), k)

    # 将当前 head 的 dC 写入临时缓冲区（形状 [B*H, BLOCK_N, BLOCK_D]）
    temp_ptrs = dC_temp_ptr + pid_bh * (BLOCK_N * BLOCK_D) + off_n[:, None] * BLOCK_D + off_d[None, :]
    tl.store(temp_ptrs, acc_dc.to(dC_temp_ptr.dtype.element_ty), mask=(off_n[:, None] < N) & (off_d[None, :] < D))
@triton.jit
def center_att_bwd_kernel(
    dOut_ckw_ptr, dOut_ck_ptr,     # 两个输出的梯度
    K_ptr, C_ptr, dK_ptr, dC_temp_ptr,
    stride_kb, stride_kh, stride_ks, stride_kd,
    stride_ch, stride_cn, stride_cd,
    stride_ob, stride_oh, stride_os, stride_on,
    B, H, S, D, N, G,
    decay_scale,
    BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    batch_idx = pid_bh // H
    head_idx = pid_bh % H
    head_idx_c = head_idx // G

    off_n = tl.arange(0, BLOCK_N)
    off_d = tl.arange(0, BLOCK_D)

    # 加载 Center
    c_ptrs = C_ptr + head_idx_c * stride_ch + off_n[:, None] * stride_cn + off_d[None, :] * stride_cd
    c = tl.load(c_ptrs, mask=(off_n[:, None] < N) & (off_d[None, :] < D), other=0.0).to(tl.float32)

    acc_dc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)

    for s_offset in range(0, S, BLOCK_S):
        off_s = s_offset + tl.arange(0, BLOCK_S)
        mask_s = off_s[:, None] < S

        # 加载 K
        k_ptrs = K_ptr + batch_idx * stride_kb + head_idx * stride_kh + off_s[:, None] * stride_ks + off_d[None, :] * stride_kd
        k = tl.load(k_ptrs, mask=mask_s & (off_d[None, :] < D), other=0.0).to(tl.float32)

        # 加载两个梯度
        dout_ckw_ptrs = dOut_ckw_ptr + batch_idx * stride_ob + head_idx * stride_oh + off_s[:, None] * stride_os + off_n[None, :] * stride_on
        dout_ckw = tl.load(dout_ckw_ptrs, mask=mask_s & (off_n[None, :] < N), other=0.0).to(tl.float32)

        dout_ck_ptrs = dOut_ck_ptr + batch_idx * stride_ob + head_idx * stride_oh + off_s[:, None] * stride_os + off_n[None, :] * stride_on
        dout_ck = tl.load(dout_ck_ptrs, mask=mask_s & (off_n[None, :] < N), other=0.0).to(tl.float32)

        # 重计算前向中间变量
        x = tl.dot(k, tl.trans(c))                     # [BLOCK_S, BLOCK_N]
        ck = stable_logsigmoid(x) / decay_scale        # ck = logsigmoid(x)/scale
        exp_ck = tl.exp(ck)                            # exp(ck)

        # 组合对 ck 的梯度：dL/dck = dL/dckw * (-exp(ck)) + dL/dck
        d_ck = dout_ckw * (-exp_ck) + dout_ck

        # dck/dx = (1/scale) * sigmoid(-x) = (1/scale) * (1 - sigmoid(x))
        sig_x = tl.sigmoid(x)
        d_ck_d_x = (1.0 / decay_scale) * (1.0 - sig_x)

        # dL/dx = dL/dck * dck/dx
        dx = d_ck * d_ck_d_x

        # 计算 dK
        dk = tl.dot(dx.to(c.dtype), c)
        dk_ptrs = dK_ptr + batch_idx * stride_kb + head_idx * stride_kh + off_s[:, None] * stride_ks + off_d[None, :] * stride_kd
        tl.store(dk_ptrs, dk.to(dK_ptr.dtype.element_ty), mask=mask_s & (off_d[None, :] < D))

        # 累加 dC
        acc_dc += tl.dot(tl.trans(dx.to(k.dtype)), k)

    # 写入临时 dC 缓冲区
    temp_ptrs = dC_temp_ptr + pid_bh * (BLOCK_N * BLOCK_D) + off_n[:, None] * BLOCK_D + off_d[None, :]
    tl.store(temp_ptrs, acc_dc.to(dC_temp_ptr.dtype.element_ty), mask=(off_n[:, None] < N) & (off_d[None, :] < D))

def center_att_fwd(
    k, center, decay_scale,
    B, H, S, D,
    # h_c, N,
    BK=64, BN=64, BD=64
):
    # B, H, S, D = k.shape
    _, h_c, N, _ = center.shape
    G = H // h_c
    ckw = torch.empty((B, H, S, N), device=k.device, dtype=k.dtype)
    ck = torch.empty((B, H, S, N), device=k.device, dtype=k.dtype)

    BK = 64
    BN = triton.next_power_of_2(N)
    BD = triton.next_power_of_2(D)
    grid = (triton.cdiv(S, BK), B * H)
    center_att_fwd_kernel[grid](
        k, center.squeeze(0), ckw, ck,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        center.stride(1), center.stride(2), center.stride(3),
        ckw.stride(0), ckw.stride(1), ckw.stride(2), ckw.stride(3),
        B, H, S, D, N, G, decay_scale,
        BLOCK_S=BK, BLOCK_N=BN, BLOCK_D=BD
    )
    return ckw, ck

def center_att_bwd(
    grad_ckw,            # 对 ckw 的梯度
    grad_ck,             # 对 ck 的梯度
    k, center, decay_scale,
    B, H, S, D,
    BK=64, BN=64, BD=64
):
    B, H, S, D = k.shape
    _, h_c, N, _ = center.shape
    G = H // h_c
    BK, BN, BD = 64, triton.next_power_of_2(N), triton.next_power_of_2(D)

    dk = torch.empty_like(k)
    # 临时缓冲区存放每个 head 的 dC
    dc_temp = torch.zeros((B * H, BN, BD), device=k.device, dtype=torch.float32)
    # print(f"Backward: B={B}, H={H}, S={S}, D={D}, N={N}, G={G}")
    # print(f"Backward: grad_ckw shape={grad_ckw.shape}, grad_ck shape={grad_ck.shape}, k shape={k.shape}, center shape={center.shape}")

    grid = (B * H,)
    center_att_bwd_kernel[grid](
        grad_ckw.contiguous(), grad_ck.contiguous(),
        k, center.squeeze(0), dk, dc_temp,
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        center.stride(1), center.stride(2), center.stride(3),
        grad_ckw.stride(0), grad_ckw.stride(1), grad_ckw.stride(2), grad_ckw.stride(3),
        B, H, S, D, N, G, decay_scale,
        BLOCK_S=BK, BLOCK_N=BN, BLOCK_D=BD
    )
    # print(f"Backward: dc_temp shape={dc_temp.shape}, dk shape={dk.shape}, k shape={k.shape}, center shape={center.shape}")

    # 聚合梯度
    dc_full = dc_temp[:, :N, :D].view(B, -1, N, D)
    dc_full = dc_full.view(B, h_c, G, N, D).sum(dim=(0, 2))
    dc_final = dc_full.unsqueeze(0).to(center.dtype)

    return dk, dc_final, None

# ========== PyTorch Function ==========
class CenterAttFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, center, decay_scale):
        B, H, S, D = k.shape
        _, h_c, N, _ = center.shape
        G = H // h_c
        BK, BN, BD = 64, triton.next_power_of_2(N), triton.next_power_of_2(D)

        ckw, ck = center_att_fwd(k, center, decay_scale, B, H, S, D, BK=BK, BN=BN, BD=BD)

        ctx.save_for_backward(k, center)
        ctx.decay_scale = decay_scale
        ctx.G = G
        ctx.N = N
        ctx.BK, ctx.BN, ctx.BD = BK, BN, BD
        return ckw, ck   # 返回两个输出

    @staticmethod
    def backward(ctx, grad_ckw, grad_ck):
        k, center = ctx.saved_tensors
        B, H, S, D = k.shape
        _, h_c, N, _ = center.shape

        dk, dc, _ = center_att_bwd(
            grad_ckw, grad_ck, k, center, ctx.decay_scale,
            B, H, S, D,
            BK=ctx.BK, BN=ctx.BN, BD=ctx.BD
        )
        return dk, dc, None

class CenterAttFunctiontmp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, k, center, decay_scale):
        B, H, S, D = k.shape
        _, h_c, N, _ = center.shape
        G = H // h_c
        out = torch.empty((B, H, S, N), device=k.device, dtype=k.dtype)

        BK = 64
        BN = triton.next_power_of_2(N)
        BD = triton.next_power_of_2(D)
        grid = (triton.cdiv(S, BK), B * H)
        center_att_fwd_kernel[grid](
            k, center.squeeze(0), out,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            center.stride(1), center.stride(2), center.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            B, H, S, D, N, G, decay_scale,
            BLOCK_S=BK, BLOCK_N=BN, BLOCK_D=BD
        )
        ctx.save_for_backward(k, center)
        ctx.decay_scale = decay_scale
        ctx.G = G
        return out

    @staticmethod
    def backward(ctx, dout):
        k, center = ctx.saved_tensors
        B, H, S, D = k.shape
        _, h_c, N, _ = center.shape
        G = ctx.G
        decay_scale = ctx.decay_scale

        dk = torch.empty_like(k)
        BN = triton.next_power_of_2(N)
        BD = triton.next_power_of_2(D)
        # 临时缓冲区存放每个 head 的 dC（float32 累加）
        dc_temp = torch.zeros((B * H, BN, BD), device=k.device, dtype=torch.float32)

        grid = (B * H,)
        center_att_bwd_kernel[grid](
            dout.contiguous(), k, center.squeeze(0), dk, dc_temp,
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            center.stride(1), center.stride(2), center.stride(3),
            dout.stride(0), dout.stride(1), dout.stride(2), dout.stride(3),
            B, H, S, D, N, G, decay_scale,
            BLOCK_S=64, BLOCK_N=BN, BLOCK_D=BD
        )

        # 聚合梯度：将同一组 head 的梯度求和，并压缩 batch 和 group 维度
        # dc_temp 形状 [B*H, BN, BD] -> [B, H, N, D] -> [B, h_c, G, N, D] -> sum over batch and group -> [1, h_c, N, D]
        dc_full = dc_temp[:, :N, :D].view(B, H, N, D)            # 每个 head 都有梯度
        dc_full = dc_full.view(B, h_c, G, N, D).sum(dim=(0, 2))  # 求和 batch 和 group
        dc_final = dc_full.unsqueeze(0).to(center.dtype)         # [1, h_c, N, D]

        return dk, dc_final, None

# ========== 测试（放宽公差以适应 bfloat16）==========
def test_center_op_dual_output():
    B, H, S, D, N = 2, 8, 128, 64, 32
    h_c = 2
    decay_scale = 1.5
    dtype = torch.bfloat16
    device = "cuda"

    k = torch.randn(B, H, S, D, device=device, dtype=dtype, requires_grad=True)
    center = torch.randn(1, h_c, N, D, device=device, dtype=dtype, requires_grad=True)

    # PyTorch 参考
    mk1 = center[:, :, None].expand(B, h_c, H//h_c, N, D).reshape(B, H, N, D)
    raw_att = mk1 @ k.transpose(-1, -2)                     # [B, H, N, S]
    ck = torch.nn.functional.logsigmoid(raw_att).transpose(-1, -2) / decay_scale   # [B, H, S, N]
    ckw = 1 - ck.exp()

    # 构造一个同时依赖 ckw 和 ck 的损失函数（例如求和）
    loss_ref = ckw.sum() + ck.sum()
    loss_ref.backward()
    grad_k_ref = k.grad.clone()
    grad_c_ref = center.grad.clone()

    k.grad.zero_()
    center.grad.zero_()

    # Triton 实现
    ckw_tri, ck_tri = CenterAttFunction.apply(k, center, decay_scale)
    loss_tri = ckw_tri.sum() + ck_tri.sum()
    loss_tri.backward()

    atol, rtol = (0.02, 0.02) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(ckw_tri, ckw, atol=atol, rtol=rtol)
    torch.testing.assert_close(ck_tri, ck, atol=atol, rtol=rtol)
    torch.testing.assert_close(k.grad, grad_k_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(center.grad, grad_c_ref, atol=atol, rtol=rtol)
    print("✅ Dual output gradient test passed!")

if __name__ == "__main__":
    test_center_op_dual_output()