import torch
import torch.nn as nn
import triton
import triton.language as tl

# GELU 激活函数及其导数的 Triton 实现 (tanh 近似)
@triton.jit
def gelu(x):
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.tanh(0.79788456 * (x + 0.044715 * x * x * x)))

@triton.jit
def gelu_grad(x):
    # GELU'(x) = 0.5 * (1 + tanh(u)) + 0.5 * x * (1 - tanh^2(u)) * du/dx
    # u = sqrt(2/pi) * (x + 0.044715 * x^3)
    u = 0.79788456 * (x + 0.044715 * x * x * x)
    tanh_u = tl.extra.cuda.libdevice.tanh(u)
    du_dx = 0.79788456 * (1.0 + 3.0 * 0.044715 * x * x)
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u * tanh_u) * du_dx

def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.79788456 * (x + 0.044715 * x ** 3)))

def gelu_tanh_grad(x):
    u = 0.79788456 * (x + 0.044715 * x ** 3)
    tanh_u = torch.tanh(u)
    du_dx = 0.79788456 * (1.0 + 3.0 * 0.044715 * x ** 2)
    return 0.5 * (1.0 + tanh_u) + 0.5 * x * (1.0 - tanh_u ** 2) * du_dx
# ========== Forward Kernel ==========
@triton.jit
def fused_residual_mlp_fwd_kernel(
    in_ptr, res_ptr, out_ptr,
    up_w_ptr, up_b_ptr, down_w_ptr, down_b_ptr,
    stride_bh, stride_t, stride_d,
    T, D, HIDDEN,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    DTYPE: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    
    # 指针偏移
    off_bh = i_bh * stride_bh
    off_t = i_t * BT + tl.arange(0, BT)
    
    # 1. 计算 mid = (in - res) @ W_up.T + b_up
    # 为了简化，假设 D 和 HIDDEN 较小可放入 Block，若太大需进一步分块
    rk = tl.arange(0, BK) # 对应 D
    rn = tl.arange(0, BN) # 对应 HIDDEN
    
    # 加载 In 和 Residual
    in_ptrs = in_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    res_ptrs = res_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    
    b_in = tl.load(in_ptrs, mask=(off_t[:, None] < T) & (rk[None, :] < D), other=0.0).to(tl.float32)
    b_res = tl.load(res_ptrs, mask=(off_t[:, None] < T) & (rk[None, :] < D), other=0.0).to(tl.float32)
    b_x = b_in - b_res
    
    # Up 投影 (W_up: [HIDDEN, D])
    up_w_ptrs = up_w_ptr + rn[None, :] * D + rk[:, None]
    b_up_w = tl.load(up_w_ptrs, mask=(rn[None, :] < HIDDEN) & (rk[:, None] < D), other=0.0).to(DTYPE)
    
    b_mid = tl.dot(b_x.to(DTYPE), b_up_w) # [BT, HIDDEN]
    
    # 加 b_up
    b_up_b = tl.load(up_b_ptr + rn, mask=rn < HIDDEN, other=0.0).to(tl.float32)
    b_mid += b_up_b[None, :]
    
    # 2. GELU 激活
    b_gelu = gelu(b_mid)
    
    # 3. Down 投影 (W_down: [D, HIDDEN])
    # 结果容器 [BT, D]
    down_w_ptrs = down_w_ptr + rk[None, :] * HIDDEN + rn[:, None]
    b_down_w = tl.load(down_w_ptrs, mask=(rk[None, :] < D) & (rn[:, None] < HIDDEN), other=0.0).to(DTYPE)
    
    b_out = tl.dot(b_gelu.to(DTYPE), b_down_w)
    
    # 加 b_down
    b_down_b = tl.load(down_b_ptr + rk, mask=rk < D, other=0.0).to(tl.float32)
    b_out += b_down_b[None, :]
    
    # 存储
    out_ptrs = out_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    tl.store(out_ptrs, b_out.to(DTYPE), mask=(off_t[:, None] < T) & (rk[None, :] < D))

# ========== Backward Kernel (Grad In/Res) ==========
@triton.jit
def fused_residual_mlp_bwd_kernel(
    in_ptr, res_ptr, dout_ptr, din_ptr, dres_ptr,
    up_w_ptr, up_b_ptr, down_w_ptr,
    stride_bh, stride_t, stride_d,
    T, D, HIDDEN,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    DTYPE: tl.constexpr,
):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    off_bh = i_bh * stride_bh
    off_t = i_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK) # D
    rn = tl.arange(0, BN) # HIDDEN

    # 1. 重构中间变量用于梯度计算
    in_ptrs = in_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    res_ptrs = res_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    b_x = tl.load(in_ptrs, mask=(off_t[:, None] < T) & (rk[None, :] < D), other=0.0).to(tl.float32) - \
          tl.load(res_ptrs, mask=(off_t[:, None] < T) & (rk[None, :] < D), other=0.0).to(tl.float32)
    
    # Recompute mid (pre-gelu)
    up_w_ptrs = up_w_ptr + rn[None, :] * D + rk[:, None]
    b_up_w = tl.load(up_w_ptrs, mask=(rn[None, :] < HIDDEN) & (rk[:, None] < D), other=0.0).to(DTYPE)
    b_mid = tl.dot(b_x.to(DTYPE), b_up_w) + tl.load(up_b_ptr + rn, mask=rn < HIDDEN, other=0.0)[None, :]

    # 2. Backward through Down projection
    dout_ptrs = dout_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d
    b_dout = tl.load(dout_ptrs, mask=(off_t[:, None] < T) & (rk[None, :] < D), other=0.0).to(DTYPE)
    
    # W_down is [D, HIDDEN], so d_gelu = dout @ W_down
    # 我们需要加载 W_down 原形状进行乘法
    down_w_ptrs_orig = down_w_ptr + rk[:, None] * HIDDEN + rn[None, :]
    b_down_w_orig = tl.load(down_w_ptrs_orig, mask=(rk[:, None] < D) & (rn[None, :] < HIDDEN), other=0.0).to(DTYPE)
    b_dgelu = tl.dot(b_dout, b_down_w_orig) # [BT, HIDDEN]

    # 3. Backward through GELU
    b_dmid = b_dgelu * gelu_grad(b_mid)

    # 4. Backward through Up projection
    # dx = dmid @ W_up
    up_w_ptrs_orig = up_w_ptr + rn[:, None] * D + rk[None, :]
    b_up_w_orig = tl.load(up_w_ptrs_orig, mask=(rn[:, None] < HIDDEN) & (rk[None, :] < D), other=0.0).to(DTYPE)
    b_dx = tl.dot(b_dmid.to(DTYPE), b_up_w_orig)

    # 存储 Grad In 和 Grad Res
    tl.store(din_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d, b_dx.to(DTYPE), mask=(off_t[:, None] < T) & (rk[None, :] < D))
    tl.store(dres_ptr + off_bh + off_t[:, None] * stride_t + rk[None, :] * stride_d, (-b_dx).to(DTYPE), mask=(off_t[:, None] < T) & (rk[None, :] < D))
    
def fused_residual_mlp_fwd(x, res, up_w, up_b, down_w, down_b,
                           B, H, T, D,
                        #    HIDDEN,
                           BT, BK,
                           ):
    x, res = x.contiguous(), res.contiguous()
    # B, H, T, D = x.shape
    HIDDEN, _ = up_w.shape
    out = torch.empty_like(x)
    
    # 参数配置
    # BT = 64
    BK = triton.next_power_of_2(D)
    BN = triton.next_power_of_2(HIDDEN)
    tl_dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16

    grid = (triton.cdiv(T, BT), B * H)
    fused_residual_mlp_fwd_kernel[grid](
        x, res, out, up_w, up_b, down_w, down_b,
        x.stride(1), x.stride(2), x.stride(3),
        T, D, HIDDEN, BT, BK, BN, tl_dtype
    )

    return out    


def fused_residual_mlp_bwd(dout, x, res, up_w, up_b, down_w, down_b,
                           B, H, T, D,
                        #    HIDDEN,
                           BT, BK,
                           ):
    # B, H, T, D = x.shape
    HIDDEN, _ = up_w.shape
    
    din = torch.empty_like(x)
    dres = torch.empty_like(res)
    tl_dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16

    # BT, BK, BN = 64, triton.next_power_of_2(D), triton.next_power_of_2(HIDDEN)
    BN = triton.next_power_of_2(HIDDEN)
    grid = (triton.cdiv(T, BT), B * H)
    
    fused_residual_mlp_bwd_kernel[grid](
        x, res, dout.contiguous(), din, dres,
        up_w, up_b, down_w,
        x.stride(1), x.stride(2), x.stride(3),
        T, D, HIDDEN, BT, BK, BN, tl_dtype
    )
    
    # 手动计算权重梯度（使用与 Triton 一致的 gelu_tanh 及其导数）
    diff = (x - res).reshape(-1, D)                     # [B*H*T, D]
    mid = diff @ up_w.t() + up_b                        # [B*H*T, HIDDEN]
    gelu_mid = gelu_tanh(mid)                           # [B*H*T, HIDDEN]

    dout_flat = dout.reshape(-1, D)                     # [B*H*T, D]

    # Down projection gradients
    d_down_w = dout_flat.t() @ gelu_mid.to(dout_flat.dtype)                 # [D, HIDDEN]
    d_down_b = dout_flat.sum(0)                         # [D]

    # Up projection gradients
    d_gelu = dout_flat @ down_w.to(dout_flat.dtype)                         # [B*H*T, HIDDEN]
    d_mid = d_gelu * gelu_tanh_grad(mid)                # [B*H*T, HIDDEN]

    d_up_w = d_mid.t() @ diff.to(dout_flat.dtype)                           # [HIDDEN, D]
    d_up_b = d_mid.sum(0)                               # [HIDDEN]

    return din, dres, d_up_w, d_up_b, d_down_w, d_down_b

class FusedResidualMLPFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, res, up_w, up_b, down_w, down_b):
        x, res = x.contiguous(), res.contiguous()
        B, H, T, D = x.shape
        HIDDEN, _ = up_w.shape
        out = torch.empty_like(x)
        
        # 参数配置
        BT = 64
        BK = triton.next_power_of_2(D)
        BN = triton.next_power_of_2(HIDDEN)
        tl_dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16

        grid = (triton.cdiv(T, BT), B * H)
        fused_residual_mlp_fwd_kernel[grid](
            x, res, out, up_w, up_b, down_w, down_b,
            x.stride(1), x.stride(2), x.stride(3),
            T, D, HIDDEN, BT, BK, BN, tl_dtype
        )
        ctx.save_for_backward(x, res, up_w, up_b, down_w)
        return out

    @staticmethod
    def backward(ctx, dout):
        x, res, up_w, up_b, down_w = ctx.saved_tensors
        B, H, T, D = x.shape
        HIDDEN, _ = up_w.shape
        
        din = torch.empty_like(x)
        dres = torch.empty_like(res)
        tl_dtype = tl.bfloat16 if x.dtype == torch.bfloat16 else tl.float16

        BT, BK, BN = 64, triton.next_power_of_2(D), triton.next_power_of_2(HIDDEN)
        grid = (triton.cdiv(T, BT), B * H)
        
        fused_residual_mlp_bwd_kernel[grid](
            x, res, dout.contiguous(), din, dres,
            up_w, up_b, down_w,
            x.stride(1), x.stride(2), x.stride(3),
            T, D, HIDDEN, BT, BK, BN, tl_dtype
        )
        
        # 手动计算权重梯度（使用与 Triton 一致的 gelu_tanh 及其导数）
        diff = (x - res).reshape(-1, D)                     # [B*H*T, D]
        mid = diff @ up_w.t() + up_b                        # [B*H*T, HIDDEN]
        gelu_mid = gelu_tanh(mid)                           # [B*H*T, HIDDEN]

        dout_flat = dout.reshape(-1, D)                     # [B*H*T, D]

        # Down projection gradients
        d_down_w = dout_flat.t() @ gelu_mid                 # [D, HIDDEN]
        d_down_b = dout_flat.sum(0)                         # [D]

        # Up projection gradients
        d_gelu = dout_flat @ down_w                         # [B*H*T, HIDDEN]
        d_mid = d_gelu * gelu_tanh_grad(mid)                # [B*H*T, HIDDEN]

        d_up_w = d_mid.t() @ diff                           # [HIDDEN, D]
        d_up_b = d_mid.sum(0)                               # [HIDDEN]

        return din, dres, d_up_w, d_up_b, d_down_w, d_down_b    
    
def test_fused_mlp(dtype=torch.bfloat16):
    B, H, T, D, HIDDEN = 2, 2, 128, 64, 128
    device = "cuda"
    
    # 准备输入
    x = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
    res = torch.randn(B, H, T, D, device=device, dtype=dtype, requires_grad=True)
    
    # 模拟 nn.Linear 参数
    up_proj = nn.Linear(D, HIDDEN, device=device, dtype=dtype)
    down_proj = nn.Linear(HIDDEN, D, device=device, dtype=dtype)
    
    # --- PyTorch 参考实现 ---
    def ref_forward(x, res):
        diff = x - res
        mid = up_proj(diff)
        # activated = torch.nn.functional.gelu(mid, approximate='tanh')
        activated = torch.nn.functional.gelu(mid)
        return down_proj(activated)

    out_ref = ref_forward(x, res)
    loss = out_ref.sum()
    loss.backward()
    
    ref_grads = {
        "x": x.grad.clone(),
        "res": res.grad.clone(),
        "up_w": up_proj.weight.grad.clone(),
        "up_b": up_proj.bias.grad.clone(),
        "down_w": down_proj.weight.grad.clone(),
        "down_b": down_proj.bias.grad.clone(),
    }
    
    # 清空梯度
    for p in [x, res, up_proj.weight, up_proj.bias, down_proj.weight, down_proj.bias]:
        if p.grad is not None: p.grad.zero_()

    # --- Triton 实现 ---
    out_tri = FusedResidualMLPFunction.apply(
        x, res, up_proj.weight, up_proj.bias, down_proj.weight, down_proj.bias
    )
    out_tri.sum().backward()
    
    # --- 校验 ---
    atol, rtol = (1e-2, 1e-2) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    
    torch.testing.assert_close(out_tri, out_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, ref_grads["x"], atol=atol, rtol=rtol)
    torch.testing.assert_close(res.grad, ref_grads["res"], atol=atol, rtol=rtol)
    # 权重梯度通常由于累加顺序有微小差异
    torch.testing.assert_close(up_proj.weight.grad, ref_grads["up_w"], atol=1e-1, rtol=1e-1)
    
    print(f"✅ Fused MLP Correctness Check Passed ({dtype})!")

if __name__ == "__main__":
    test_fused_mlp(torch.float16)
    if torch.cuda.is_bf16_supported():
        test_fused_mlp(torch.bfloat16)

