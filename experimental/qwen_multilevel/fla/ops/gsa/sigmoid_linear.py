import torch
import torch.nn as nn
import triton
import triton.language as tl
import torch
import torch.nn as nn
import triton
import triton.language as tl

# ========== Forward Kernel (Fused Sigmoid-Linear) ==========
@triton.jit
def sigmoid_linear_fwd_kernel(
    ok_ptr, p_ptr, weight_ptr, bias_ptr,
    stride_ok_bh, stride_ok_t, stride_ok_d,
    stride_p_bh, stride_p_t, stride_p_d,
    stride_w_out, stride_w_in,
    T, S_IN, S_OUT,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    DTYPE: tl.constexpr, # 传入 tl.float16 或 tl.bfloat16
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)

    curr_ok_ptr = ok_ptr + i_bh * stride_ok_bh
    curr_p_ptr = p_ptr + i_bh * stride_p_bh

    rm = i_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK)
    
    # 1. Load ok: [BT, BK]
    ok_ptrs = curr_ok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    mask_ok = (rm[:, None] < T) & (rk[None, :] < S_IN)
    
    # 直接以 16 位加载并计算 sigmoid
    b_ok = tl.load(ok_ptrs, mask=mask_ok, other=0.0).to(DTYPE)
    b_sig = tl.sigmoid(b_ok) 

    # 2. Matmul: Sigmoid(ok) @ W.T
    acc = tl.zeros((BT, BN), dtype=tl.float32) # 使用 fp32 累加保证精度
    
    for start_n in range(0, S_OUT, BN):
        rn = start_n + tl.arange(0, BN)
        # W 布局为 (S_OUT, S_IN), 读取转置块 (S_IN, BN)
        w_ptrs = weight_ptr + rk[:, None] * stride_w_in + rn[None, :] * stride_w_out
        mask_w = (rk[:, None] < S_IN) & (rn[None, :] < S_OUT)
        b_w = tl.load(w_ptrs, mask=mask_w, other=0.0).to(DTYPE)
        
        # Tensor Core 执行核心
        acc = tl.dot(b_sig, b_w, acc)
        
        # 3. Add Bias & Store
        if bias_ptr is not None:
            b_bias = tl.load(bias_ptr + rn, mask=rn < S_OUT, other=0.0).to(tl.float32)
            final_acc = acc + b_bias[None, :]
        else:
            final_acc = acc
            
        p_ptrs = curr_p_ptr + rm[:, None] * stride_p_t + rn[None, :] * stride_p_d
        tl.store(p_ptrs, final_acc.to(DTYPE), mask=(rm[:, None] < T) & (rn[None, :] < S_OUT))

# ========== Backward Kernel (Calculating dOK) ==========
@triton.jit
def sigmoid_linear_bwd_kernel(
    ok_ptr, dp_ptr, weight_ptr, dok_ptr,
    stride_ok_bh, stride_ok_t, stride_ok_d,
    stride_dp_bh, stride_dp_t, stride_dp_d,
    stride_w_out, stride_w_in,
    T, S_IN, S_OUT,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
    DTYPE: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)

    rm = i_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK) 
    curr_dp_ptr = dp_ptr + i_bh * stride_dp_bh
    curr_ok_ptr = ok_ptr + i_bh * stride_ok_bh
    curr_dok_ptr = dok_ptr + i_bh * stride_ok_bh

    # 1. d_sig = dp @ W
    d_sig_acc = tl.zeros((BT, BK), dtype=tl.float32)
    for start_n in range(0, S_OUT, BN):
        rn_curr = start_n + tl.arange(0, BN)
        dp_ptrs = curr_dp_ptr + rm[:, None] * stride_dp_t + rn_curr[None, :] * stride_dp_d
        w_ptrs = weight_ptr + rn_curr[:, None] * stride_w_out + rk[None, :] * stride_w_in
        
        b_dp = tl.load(dp_ptrs, mask=(rm[:, None] < T) & (rn_curr[None, :] < S_OUT), other=0.0).to(DTYPE)
        b_w = tl.load(w_ptrs, mask=(rn_curr[:, None] < S_OUT) & (rk[None, :] < S_IN), other=0.0).to(DTYPE)
        
        d_sig_acc = tl.dot(b_dp, b_w, d_sig_acc)

    # 2. dok = d_sig * sig(ok) * (1 - sig(ok))
    ok_ptrs = curr_ok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    b_ok = tl.load(ok_ptrs, mask=(rm[:, None] < T) & (rk[None, :] < S_IN), other=0.0).to(tl.float32)
    b_s = tl.sigmoid(b_ok)
    b_dok = d_sig_acc * (b_s * (1.0 - b_s))

    # 3. Store
    dok_ptrs = curr_dok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    tl.store(dok_ptrs, b_dok.to(DTYPE), mask=(rm[:, None] < T) & (rk[None, :] < S_IN))
# ========== Forward Kernel ==========
@triton.jit
def sigmoid_linear_fwd_kernel(
    ok_ptr, p_ptr, weight_ptr, bias_ptr,
    stride_ok_bh, stride_ok_t, stride_ok_d,
    stride_p_bh, stride_p_t, stride_p_d,
    stride_w_out, stride_w_in,  # 针对 nn.Linear.weight 的 stride
    T, S_IN, S_OUT,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)

    # 偏移到当前 batch/head
    curr_ok_ptr = ok_ptr + i_bh * stride_ok_bh
    curr_p_ptr = p_ptr + i_bh * stride_p_bh

    # 准备 ok 的 block pointer: [BT, BK]
    # 我们假设 S_IN 较小，直接一次性读取 BK (即 S_IN 的最近2幂次)
    rm = i_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK)
    
    # 指针计算 (手动计算偏移比 block_ptr 在这种非标准 stride 下更稳健)
    ok_ptrs = curr_ok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    mask_ok = (rm[:, None] < T) & (rk[None, :] < S_IN)
    
    b_ok = tl.load(ok_ptrs, mask=mask_ok, other=0.0).to(tl.float32)
    b_sig = tl.sigmoid(b_ok) # [BT, BK]

    # 结果缓存
    acc = tl.zeros((BT, BN), dtype=tl.float32)
    
    # 遍历 S_OUT 维度 (BN)
    for start_n in range(0, S_OUT, BN):
        rn = start_n + tl.arange(0, BN)
        # 权重权重存储为 (S_OUT, S_IN)，我们要算 sig(ok) @ W.T
        # 所以 w_ptr 需要读取形状为 (S_IN, BN) 的块
        w_ptrs = weight_ptr + rk[:, None] * stride_w_in + rn[None, :] * stride_w_out
        mask_w = (rk[:, None] < S_IN) & (rn[None, :] < S_OUT)
        b_w = tl.load(w_ptrs, mask=mask_w, other=0.0).to(tl.float32)
        
        # dot: [BT, BK] @ [BK, BN] -> [BT, BN]
        acc = tl.dot(b_sig.to(tl.float16), b_w.to(tl.float16))
        
        # 加偏置
        if bias_ptr is not None:
            b_bias = tl.load(bias_ptr + rn, mask=rn < S_OUT, other=0.0).to(tl.float32)
            acc += b_bias[None, :]
        
        # 写入结果
        p_ptrs = curr_p_ptr + rm[:, None] * stride_p_t + rn[None, :] * stride_p_d
        mask_p = (rm[:, None] < T) & (rn[None, :] < S_OUT)
        tl.store(p_ptrs, acc.to(p_ptr.dtype.element_ty), mask=mask_p)

# ========== Backward Kernel (Calculating dOK) ==========
@triton.jit
def sigmoid_linear_bwd_kernel(
    ok_ptr, dp_ptr, weight_ptr, dok_ptr,
    stride_ok_bh, stride_ok_t, stride_ok_d,
    stride_dp_bh, stride_dp_t, stride_dp_d,
    stride_w_out, stride_w_in,
    T, S_IN, S_OUT,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
):
    i_t = tl.program_id(0)
    i_bh = tl.program_id(1)

    rm = i_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK) # BK 对应 S_IN
    rn = tl.arange(0, BN) # BN 对应 S_OUT

    curr_dp_ptr = dp_ptr + i_bh * stride_dp_bh
    curr_ok_ptr = ok_ptr + i_bh * stride_ok_bh
    curr_dok_ptr = dok_ptr + i_bh * stride_ok_bh

    # 1. 计算 d_sig = dp @ W
    # dp: [BT, S_OUT], W: [S_OUT, S_IN] -> d_sig: [BT, S_IN]
    d_sig = tl.zeros((BT, BK), dtype=tl.float32)
    
    for start_n in range(0, S_OUT, BN):
        rn_curr = start_n + tl.arange(0, BN)
        dp_ptrs = curr_dp_ptr + rm[:, None] * stride_dp_t + rn_curr[None, :] * stride_dp_d
        w_ptrs = weight_ptr + rn_curr[:, None] * stride_w_out + rk[None, :] * stride_w_in
        
        b_dp = tl.load(dp_ptrs, mask=(rm[:, None] < T) & (rn_curr[None, :] < S_OUT), other=0.0)
        b_w = tl.load(w_ptrs, mask=(rn_curr[:, None] < S_OUT) & (rk[None, :] < S_IN), other=0.0)
        
        d_sig += tl.dot(b_dp.to(tl.float16), b_w.to(tl.float16))

    # 2. dok = d_sig * sig(ok) * (1 - sig(ok))
    ok_ptrs = curr_ok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    b_ok = tl.load(ok_ptrs, mask=(rm[:, None] < T) & (rk[None, :] < S_IN), other=0.0).to(tl.float32)
    b_s = tl.sigmoid(b_ok)
    b_dok = d_sig * (b_s * (1.0 - b_s))

    # 3. Store
    dok_ptrs = curr_dok_ptr + rm[:, None] * stride_ok_t + rk[None, :] * stride_ok_d
    tl.store(dok_ptrs, b_dok.to(dok_ptr.dtype.element_ty), mask=(rm[:, None] < T) & (rk[None, :] < S_IN))

# ========== PyTorch Module & Autograd ==========

def sigmoid_linear_fwd(ok, weight, bias,
                       B, H, T, 
                    #    S_IN, S_OUT,
                       BT, BN, BK=64,
                       ):
    ok = ok.contiguous()
    B, H, T, S_IN = ok.shape
    S_OUT, S_IN = weight.shape
    p = torch.empty((B, H, T, S_OUT), device=ok.device, dtype=ok.dtype)
    
    BT, BN = 64, 64
    BK = triton.next_power_of_2(S_IN)
    
    grid = (triton.cdiv(T, BT), B * H)
    sigmoid_linear_fwd_kernel[grid](
        ok, p, weight, bias,
        ok.stride(1), ok.stride(2), ok.stride(3),
        p.stride(1), p.stride(2), p.stride(3),
        weight.stride(0), weight.stride(1),
        T, S_IN, S_OUT,
        BT=BT, BK=BK, BN=BN
    )
    return p

def sigmoid_linear_bwd(
    ok, dp, weight, bias,
    B, H, T, 
    # S_IN, S_OUT,
    BT=64, BN=64,
):
    # B, H, T, S_IN = ok.shape
    S_OUT, S_IN = weight.shape
    dok = torch.empty_like(ok)
    
    # BT, BN = 64, 64
    BK = triton.next_power_of_2(S_IN)
    
    grid = (triton.cdiv(T, BT), B * H)
    sigmoid_linear_bwd_kernel[grid](
        ok, dp, weight, dok,
        ok.stride(1), ok.stride(2), ok.stride(3),
        dp.stride(1), dp.stride(2), dp.stride(3),
        weight.stride(0), weight.stride(1),
        T, S_IN, S_OUT,
        BT=BT, BK=BK, BN=BN
    )
    
    # 计算参数梯度
    sig_ok = torch.sigmoid(ok).reshape(-1, S_IN)
    dp_flat = dp.reshape(-1, S_OUT)
    dw = dp_flat.t() @ sig_ok # (S_OUT, S_IN)
    db = dp_flat.sum(0) if bias is not None else None
    
    return dok, dw, db

class FusedSigmoidLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ok, weight, bias):
        ok = ok.contiguous()
        B, H, T, S_IN = ok.shape
        S_OUT, _ = weight.shape
        p = torch.empty((B, H, T, S_OUT), device=ok.device, dtype=ok.dtype)
        
        BT, BN = 64, 64
        BK = triton.next_power_of_2(S_IN)
        
        grid = (triton.cdiv(T, BT), B * H)
        sigmoid_linear_fwd_kernel[grid](
            ok, p, weight, bias,
            ok.stride(1), ok.stride(2), ok.stride(3),
            p.stride(1), p.stride(2), p.stride(3),
            weight.stride(0), weight.stride(1),
            T, S_IN, S_OUT,
            BT=BT, BK=BK, BN=BN
        )
        ctx.save_for_backward(ok, weight, bias)
        return p

    @staticmethod
    def backward(ctx, dp):
        ok, weight, bias = ctx.saved_tensors
        B, H, T, S_IN = ok.shape
        S_OUT, _ = weight.shape
        dok = torch.empty_like(ok)
        
        BT, BN = 64, 64
        BK = triton.next_power_of_2(S_IN)
        
        grid = (triton.cdiv(T, BT), B * H)
        sigmoid_linear_bwd_kernel[grid](
            ok, dp, weight, dok,
            ok.stride(1), ok.stride(2), ok.stride(3),
            dp.stride(1), dp.stride(2), dp.stride(3),
            weight.stride(0), weight.stride(1),
            T, S_IN, S_OUT,
            BT=BT, BK=BK, BN=BN
        )
        
        # 计算参数梯度
        sig_ok = torch.sigmoid(ok).reshape(-1, S_IN)
        dp_flat = dp.reshape(-1, S_OUT)
        dw = dp_flat.t() @ sig_ok # (S_OUT, S_IN)
        db = dp_flat.sum(0) if bias is not None else None
        
        return dok, dw, db

class MyModel(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)

    def forward(self, x, use_triton=False):
        if use_triton:
            return FusedSigmoidLinearFunction.apply(x, self.proj.weight, self.proj.bias)
        else:
            return self.proj(torch.sigmoid(x))

# ========== Test Suite ==========

def test_correctness(B=2, H=4, T=128, S_IN=64, S_OUT=128):
    device = "cuda"
    model = MyModel(S_IN, S_OUT).to(device)
    
    # 准备输入
    ok = torch.randn(B, H, T, S_IN, device=device, requires_grad=True)
    
    # --- Reference (PyTorch) ---
    out_ref = model(ok, use_triton=False)
    loss_ref = out_ref.sum()
    loss_ref.backward()
    
    grad_ok_ref = ok.grad.clone()
    grad_w_ref = model.proj.weight.grad.clone()
    grad_b_ref = model.proj.bias.grad.clone()
    
    # 清空梯度
    ok.grad.zero_()
    model.proj.weight.grad.zero_()
    model.proj.bias.grad.zero_()
    
    # --- Triton ---
    out_tri = model(ok, use_triton=True)
    loss_tri = out_tri.sum()
    loss_tri.backward()
    
    # --- Comparison ---
    torch.testing.assert_close(out_tri, out_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(ok.grad, grad_ok_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(model.proj.weight.grad, grad_w_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(model.proj.bias.grad, grad_b_ref, atol=1e-3, rtol=1e-3)
    
    print("✅ Correctness Check Passed!")
    print(f"Max Diff Output: {(out_tri - out_ref).abs().max().item():.6f}")
    print(f"Max Diff Output: {(model.proj.weight.grad - grad_w_ref).abs().max().item():.6f}")

if __name__ == "__main__":
    test_correctness()