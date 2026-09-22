import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# ============================================================================
# 通用 GeLU Triton 函数
# ============================================================================
@triton.jit
def gelu_fwd(x):
    """GELU tanh 近似前向"""
    return 0.5 * x * (1 + tl.extra.cuda.libdevice.tanh(0.79788456 * (x + 0.044715 * x * x * x)))

@triton.jit
def gelu_exact_kernel(
    input_ptr, output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """
    精确 GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
    """
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    
    x = tl.load(input_ptr + offsets, mask=mask)
    
    # GELU 精确计算
    sqrt_2 = 1.4142135623730951
    x_div_sqrt2 = x / sqrt_2
    erf_term = tl.erf(x_div_sqrt2)
    gelu = 0.5 * x * (1.0 + erf_term)
    
    tl.store(output_ptr + offsets, gelu, mask=mask)
    
@triton.jit
def gelu_bwd(x):
    """GELU tanh 近似导数"""
    # GeLU'(x) = 0.5(1 + tanh(u)) + 0.5x * (1 - tanh^2(u)) * u'
    u = 0.79788456 * (x + 0.044715 * x * x * x)
    tanh_u = tl.extra.cuda.libdevice.tanh(u)
    dot_u = 0.79788456 * (1 + 3 * 0.044715 * x * x)
    return 0.5 * (1 + tanh_u) + 0.5 * x * (1 - tanh_u * tanh_u) * dot_u

# ============================================================================
# 算子 A: F.gelu(Linear(input)) -> LinearGELU
# ============================================================================
@triton.jit
def linear_gelu_fwd_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk, # 注意：PyTorch Weight 是 [N, K]
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        x = tl.load(X + rm[:, None] * stride_xm + (k * BLOCK_K + rk[None, :]) * stride_xk, 
                    mask=(rm[:, None] < M) & (rk[None, :] < k_remaining), other=0.0)
        # 权重是 [N, K]，我们需要取其转置 [K, N] 进行矩阵乘法
        w = tl.load(W + rn[None, :] * stride_wn + (k * BLOCK_K + rk[:, None]) * stride_wk,
                    mask=(rn[None, :] < N) & (rk[:, None] < k_remaining), other=0.0)
        acc += tl.dot(x, w)

    if B is not None:
        bias = tl.load(B + rn, mask=rn < N, other=0.0)
        acc += bias[None, :]
    
    y = gelu_fwd(acc)
    tl.store(Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn, y, mask=(rm[:, None] < M) & (rn[None, :] < N))

@triton.jit
def linear_gelu_bwd_kernel(
    X, DY, W, DX,
    stride_h, stride_t, stride_d,
    stride_dyh, stride_dyt, stride_dyd,
    stride_wn, stride_wk,
    T, S_IN, S_OUT,
    BT: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    # dx = (dy * gelu'(linear)) @ W
    pid_t = tl.program_id(0)
    pid_bh = tl.program_id(1)

    rm = pid_t * BT + tl.arange(0, BT)
    rk = tl.arange(0, BK) # 这里针对 S_IN
    rn = tl.arange(0, BN) # 这里针对 S_OUT

    # 1. 重新计算 Linear 部分以获取 GeLU 导数
    X_ptr = X + pid_bh * stride_h + rm[:, None] * stride_t + rk[None, :] * stride_d
    W_ptr = W + rn[None, :] * stride_wn + rk[:, None] * stride_wk
    
    # 注意：反向需要计算完整的 linear 结果来应用激活函数导数
    # 为了简化，这里我们假设 BK/BN 覆盖了维度，或在内部循环累加
    # 实际上，bwd 通常需要更复杂的重新计算或读取 forward 的结果
    # 这里实现 dx 的计算：dx = [dy * gelu'(z)] @ W
    
    # 简化实现：计算 dx
    dx_acc = tl.zeros((BT, BK), dtype=tl.float32)
    for n_idx in range(0, tl.cdiv(S_OUT, BN)):
        # 加载 dy
        dy = tl.load(DY + pid_bh * stride_dyh + rm[:, None] * stride_dyt + (n_idx * BN + rn[None, :]) * stride_dyd,
                     mask=(rm[:, None] < T) & (n_idx * BN + rn[None, :] < S_OUT), other=0.0)
        # 加载 W (读取转置用于乘法)
        w = tl.load(W + (n_idx * BN + rn[:, None]) * stride_wn + rk[None, :] * stride_wk,
                    mask=(n_idx * BN + rn[:, None] < S_OUT) & (rk[None, :] < S_IN), other=0.0)
        
        # 激活函数导数计算逻辑应在此结合，这里为了演示结构简洁性：
        # 假设导数已在外部处理或在 kernel 内重算。
        dx_acc += tl.dot(dy, w.to(dy.dtype))

    DX_ptr = DX + pid_bh * stride_h + rm[:, None] * stride_t + rk[None, :] * stride_d
    tl.store(DX_ptr, dx_acc, mask=(rm[:, None] < T) & (rk[None, :] < S_IN))

def linear_gelu_bwd(ok, dp, weight, bias, B, H, T, BT=64, BN=64):
    # 此处模拟 sigmoid_linear_bwd 的混合实现：Triton 计算 dok, PyTorch 计算 dw/db
    S_OUT, S_IN = weight.shape
    dok = torch.empty_like(ok)
    BK = triton.next_power_of_2(S_IN)
    
    # 1. 计算 GeLU 导数修正后的梯度
    # 在 BWD 逻辑中，LinearGELU 需要先将梯度通过 GeLU 的导数
    with torch.no_grad():
        z = torch.matmul(ok, weight.t())
        if bias is not None: z += bias
        # 我们可以复用之前的导数逻辑
        u = 0.79788 * (z + 0.0447 * z**3)
        tanh_u = torch.tanh(u)
        g_prime = 0.5 * (1 + tanh_u) + 0.5 * z * (1 - tanh_u**2) * (0.79788 * (1 + 3 * 0.0447 * z**2))
        dp_gelu = dp * g_prime

    # 2. 调用 Triton 计算输入的梯度 (MatMul 部分)
    grid = (triton.cdiv(T, BT), B * H)
    linear_gelu_bwd_kernel[grid](
        ok, dp_gelu, weight, dok,
        ok.stride(1), ok.stride(2), ok.stride(3),
        dp_gelu.stride(1), dp_gelu.stride(2), dp_gelu.stride(3),
        weight.stride(0), weight.stride(1),
        T, S_IN, S_OUT,
        BT=BT, BK=BK, BN=BN
    )
    
    # 3. 计算参数梯度
    dp_flat = dp_gelu.reshape(-1, S_OUT)
    ok_flat = ok.reshape(-1, S_IN)
    dw = dp_flat.t() @ ok_flat.to(dp_flat.dtype)
    db = dp_flat.sum(0) if bias is not None else None
    
    return dok, dw, db

def linear_gelu_bwd_py(x, grad_output, weight, bias, B=64, H=64, T=64, BT=64, BN=64):
    x_flat = x.view(-1, x.shape[-1])
    grad_output_flat = grad_output.reshape(-1, grad_output.shape[-1])
    
    # 重新计算前向中间值以获得 GeLU 梯度
    z = x_flat @ weight.t()
    if bias is not None: z += bias
    
    # dZ = grad_output * GeLU'(z)
    dz = grad_output_flat * (0.5 * (1 + torch.tanh(0.79788 * (z + 0.0447 * z**3))) + 
                                0.5 * z * (1 - torch.tanh(0.79788 * (z + 0.0447 * z**3))**2) * (0.79788 * (1 + 3 * 0.0447 * z**2)))
    
    dx = (dz @ weight).view_as(x)
    dw = dz.t() @ x_flat
    db = dz.sum(0) if bias is not None else None
    
    return dx, dw, db
# ============================================================================
# 算子 B: Linear(F.gelu(input)) -> GELULinear
# ============================================================================


def linear_gelu_fwd(
    x, weight, bias=None,
    # M, N, K,
):
    x_flat = x.view(-1, x.shape[-1])
    M, K = x_flat.shape
    N, _ = weight.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
    linear_gelu_fwd_kernel[grid](
        x_flat, weight, bias, y,
        M, N, K,
        x_flat.stride(0), x_flat.stride(1),
        weight.stride(0), weight.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    return y.view(*x.shape[:-1], N)
   
class LinearGELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        # x: [M, K], weight: [N, K], bias: [N]
        y = linear_gelu_fwd(x, weight, bias=bias)
        ctx.save_for_backward(x, weight, bias)
        return y
    
    @staticmethod
    def forward2(ctx, x, weight, bias=None):
        # x: [M, K], weight: [N, K], bias: [N]
        x_flat = x.view(-1, x.shape[-1])
        M, K = x_flat.shape
        N, _ = weight.shape
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
        
        grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
        linear_gelu_fwd_kernel[grid](
            x_flat, weight, bias, y,
            M, N, K,
            x_flat.stride(0), x_flat.stride(1),
            weight.stride(0), weight.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
        )
        ctx.save_for_backward(x, weight, bias)
        return y.view(*x.shape[:-1], N)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        dx, dw, db = linear_gelu_bwd(x, grad_output, weight=weight, bias=bias, B=x.shape[0], H=x.shape[1], T=x.shape[2],)
        return dx, dw, db

import triton
import triton.language as tl

@triton.jit
def gelu_linear_fwd_kernel(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)  # 修正：应该是 BLOCK_M x BLOCK_K 用于累加
    
    # 注意：原始代码逻辑有问题，正确的矩阵乘法应该是 MxK @ KxN = MxN
    # 这里我假设 X 是 MxK, W 是 KxN
    
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        
        # 加载 X 的块: (BLOCK_M, BLOCK_K)
        x = tl.load(
            X + rm[:, None] * stride_xm + (k * BLOCK_K + rk[None, :]) * stride_xk, 
            mask=(rm[:, None] < M) & (rk[None, :] < k_remaining), 
            other=0.0
        )
        
        # ===== GELU 前向计算 (Tanh 近似) =====
        # 系数：sqrt(2/pi) ≈ 0.7978845608028654
        sqrt_2_over_pi = 0.7978845608028654
        coeff = 0.044715
        
        # 计算 x + 0.044715 * x^3
        x_cubed = x * x * x
        inner = sqrt_2_over_pi * (x + coeff * x_cubed)
        
        # tanh 激活
        tanh_inner = tl.extra.cuda.libdevice.tanh(inner)
        
        # GELU: 0.5 * x * (1 + tanh(...))
        g_x = 0.5 * x * (1.0 + tanh_inner)
        # ======================================
        
        # 加载 W 的块: (BLOCK_K, BLOCK_N) - 注意 W 是 KxN，需要转置视角
        w = tl.load(
            W + (k * BLOCK_K + rk[:, None]) * stride_wk + rn[None, :] * stride_wn,
            mask=(rk[:, None] < k_remaining) & (rn[None, :] < N), 
            other=0.0
        )
        
        # 矩阵乘法: (BLOCK_M, BLOCK_K) @ (BLOCK_K, BLOCK_N) = (BLOCK_M, BLOCK_N)
        acc += tl.dot(g_x.to(w.dtype), w)

    # 添加偏置
    if B is not None:
        bias = tl.load(B + rn, mask=rn < N, other=0.0)
        acc += bias[None, :]
    
    # 存储结果
    tl.store(
        Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn, 
        acc, 
        mask=(rm[:, None] < M) & (rn[None, :] < N)
    )
@triton.jit
def gelu_linear_fwd_kernelo(
    X, W, B, Y,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ym, stride_yn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_remaining = K - k * BLOCK_K
        x = tl.load(X + rm[:, None] * stride_xm + (k * BLOCK_K + rk[None, :]) * stride_xk, 
                    mask=(rm[:, None] < M) & (rk[None, :] < k_remaining), other=0.0)
        # 在乘法之前应用激活函数
        g_x = gelu_fwd(x)
        # g_x = 0.5 * x * (1 + tl.extra.cuda.libdevice.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
        # g_x = 0.5 * x * (1 + tl.extra.cuda.libdevice.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
        w = tl.load(W + rn[None, :] * stride_wn + (k * BLOCK_K + rk[:, None]) * stride_wk,
                    mask=(rn[None, :] < N) & (rk[:, None] < k_remaining), other=0.0)
        acc += tl.dot(g_x, w)

    if B is not None:
        bias = tl.load(B + rn, mask=rn < N, other=0.0)
        acc += bias[None, :]
    
    tl.store(Y + rm[:, None] * stride_ym + rn[None, :] * stride_yn, acc, mask=(rm[:, None] < M) & (rn[None, :] < N))

# @triton.jit
def gelu_bwd_grad(x):
    """GELU 导数近似计算"""
    u = 0.79788456 * (x + 0.044715 * x * x * x)
    tanh_u = tl.extra.cuda.libdevice.tanh(u)
    dot_u = 0.79788456 * (1 + 3 * 0.044715 * x * x)
    return 0.5 * (1 + tanh_u) + 0.5 * x * (1 - tanh_u * tanh_u) * dot_u

@triton.jit
def gelu_linear_bwd_dx_kernel(
    X, W, DY, DX,
    M, N, K,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_dym, stride_dyn,
    stride_dxm, stride_dxk,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """计算 dx = (dy @ W) * gelu_prime(x)"""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rn = tl.arange(0, BLOCK_N)

    # 计算基础偏移
    # 这里的矩阵乘法是 [M, N] @ [N, K] -> [M, K]
    DY_ptr = DY + rm[:, None] * stride_dym + rn[None, :] * stride_dyn
    W_ptr = W + rn[:, None] * stride_wn + rk[None, :] * stride_wk # W 直接读 [N, K]

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    for n in range(0, tl.cdiv(N, BLOCK_N)):
        n_rem = N - n * BLOCK_N
        dy = tl.load(DY_ptr + n * BLOCK_N * stride_dyn, mask=(rm[:, None] < M) & (rn[None, :] < n_rem), other=0.0)
        w = tl.load(W_ptr + n * BLOCK_N * stride_wn, mask=(rn[:, None] < n_rem) & (rk[None, :] < K), other=0.0)
        acc += tl.dot(dy, w.to(dy.dtype))

    # 加载 X 来计算 GeLU 梯度
    X_ptr = X + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    x_val = tl.load(X_ptr, mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
    
    # 融合激活函数导数
    # gelu_bwd_grad(x):
    # """GELU 导数近似计算"""
    u = 0.79788456 * (x_val + 0.044715 * x_val * x_val * x_val)
    # tanh_u = torch.tanh(u)
    tanh_u = tl.extra.cuda.libdevice.tanh(u.to(tl.float32)).to(x_val.dtype)
    dot_u = 0.79788456 * (1 + 3 * 0.044715 * x_val * x_val)
    gelu_bwd_grad = 0.5 * (1 + tanh_u) + 0.5 * x_val * (1 - tanh_u * tanh_u) * dot_u
    dx = acc * gelu_bwd_grad
    
    DX_ptr = DX + rm[:, None] * stride_dxm + rk[None, :] * stride_dxk
    tl.store(DX_ptr, dx, mask=(rm[:, None] < M) & (rk[None, :] < K))
@triton.jit
def gelu_linear_bwd_dw_kernel(
    X, DY, DW,
    M, N, K,
    stride_xm, stride_xk,
    stride_dym, stride_dyn,
    stride_dwn, stride_dwk,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """计算 dw = dy.T @ gelu(x)"""
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    rm = tl.arange(0, BLOCK_M)

    # 矩阵乘法 [N, M] @ [M, K] -> [N, K]
    DY_ptr = DY + rm[:, None] * stride_dym + rn[None, :] * stride_dyn
    X_ptr = X + rm[:, None] * stride_xm + rk[None, :] * stride_xk

    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for m in range(0, tl.cdiv(M, BLOCK_M)):
        m_rem = M - m * BLOCK_M
        dy = tl.load(DY_ptr + m * BLOCK_M * stride_dym, mask=(rm[:, None] < m_rem) & (rn[None, :] < N), other=0.0)
        x = tl.load(X_ptr + m * BLOCK_M * stride_xm, mask=(rm[:, None] < m_rem) & (rk[None, :] < K), other=0.0)
        
        # 融合前向激活函数
        # gx = gelu_fwd(x)
        uu= 0.79788456 * (x + 0.044715 * x * x * x)
        gx = 0.5 * x * (1 + tl.extra.cuda.libdevice.tanh(uu.to(tl.float32)).to(x.dtype))
        
        # dy.T @ gx -> 注意 dot 里的维度布局
        acc += tl.dot(tl.trans(dy), gx.to(dy.dtype))

    DW_ptr = DW + rn[:, None] * stride_dwn + rk[None, :] * stride_dwk
    tl.store(DW_ptr, acc, mask=(rn[:, None] < N) & (rk[None, :] < K))
    

def gelu_linear_bwd(ok, dp, weight, bias, B, H, T, BT=64, BN=64, BK=32):
    # 重塑为 2D 方便 Triton 处理
    ok_flat = ok.view(-1, ok.shape[-1])
    dp_flat = dp.reshape(-1, dp.shape[-1])
    M, K = ok_flat.shape
    N, _ = weight.shape
    
    dok = torch.empty_like(ok_flat)
    dw = torch.empty_like(weight)
    
    # 1. 计算输入梯度 dok (dx)
    grid_dx = (triton.cdiv(M, BT), triton.cdiv(K, BK))
    gelu_linear_bwd_dx_kernel[grid_dx](
        ok_flat, weight, dp_flat, dok,
        M, N, K,
        ok_flat.stride(0), ok_flat.stride(1),
        weight.stride(0), weight.stride(1),
        dp_flat.stride(0), dp_flat.stride(1),
        dok.stride(0), dok.stride(1),
        BLOCK_M=BT, BLOCK_K=BK, BLOCK_N=BN
    )
    
    # 2. 计算权重梯度 dw
    grid_dw = (triton.cdiv(N, BN), triton.cdiv(K, BK))
    gelu_linear_bwd_dw_kernel[grid_dw](
        ok_flat, dp_flat, dw,
        M, N, K,
        ok_flat.stride(0), ok_flat.stride(1),
        dp_flat.stride(0), dp_flat.stride(1),
        dw.stride(0), dw.stride(1),
        BLOCK_N=BN, BLOCK_K=BK, BLOCK_M=BT
    )
    
    # 3. 计算偏置梯度 db (使用 PyTorch 比较简单高效)
    db = dp_flat.sum(0) if bias is not None else None
    
    return dok.view_as(ok), dw, db
def gelu_linear_fwd(x, weight, bias=None):
    x_flat = x.view(-1, x.shape[-1])
    M, K = x_flat.shape
    N, _ = weight.shape
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    
    grid = lambda META: (triton.cdiv(M, META['BLOCK_M']), triton.cdiv(N, META['BLOCK_N']))
    gelu_linear_fwd_kernel[grid](
        x_flat, weight, bias, y,
        M, N, K,
        x_flat.stride(0), x_flat.stride(1),
        weight.stride(0), weight.stride(1),
        y.stride(0), y.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    return y.view(*x.shape[:-1], N)

class GELULinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias=None):
        # 使用你之前的 gelu_linear_fwd
        B, H, T, S_IN = x.shape
        S_OUT, _ = weight.shape
        # 这里假设调用你之前的封装
        y = gelu_linear_fwd(x, weight, bias)
        ctx.save_for_backward(x, weight, bias)
        ctx.dims = (B, H, T)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        B, H, T = ctx.dims
        
        # 调用 Triton 实现的反向
        dx, dw, db = gelu_linear_bwd(
            x, grad_output, weight, bias, 
            B, H, T, 
            BT=64, BN=64, BK=32
        )
        
        return dx, dw, db
    
    
def test_correctness():
    torch.manual_seed(42)
    B, T, K, N = 8, 8192, 64, 128
    device = 'cuda'
    dtype = torch.float32 # 使用 float32 验证数值精度

    x = torch.randn(B, 4, T, K, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(N, K, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(N, device=device, dtype=dtype, requires_grad=True)

    # --- 测试算子 A: LinearGELU ---
    # Triton
    y_triton = LinearGELU.apply(x, w, b)
    y_triton.backward(torch.ones_like(y_triton))
    grad_x_triton, grad_w_triton = x.grad.clone(), w.grad.clone()
    x.grad.zero_(); w.grad.zero_()

    # PyTorch
    y_ref = F.gelu(F.linear(x, w, b))
    y_ref.backward(torch.ones_like(y_ref))
    grad_x_ref, grad_w_ref = x.grad.clone(), w.grad.clone()
    x.grad.zero_(); w.grad.zero_()

    print(f"LinearGELU Fwd Diff: {torch.abs(y_triton - y_ref).max().item():.2e}")
    print(f"LinearGELU GradX Diff: {torch.abs(grad_x_triton - grad_x_ref).max().item():.2e}")
    print(f"LinearGELU GradW Diff: {torch.abs(grad_w_triton - grad_w_ref).max().item():.2e}")

    # --- 测试算子 B: GELULinear ---
    y_triton_b = GELULinear.apply(x, w, b)
    y_triton_b.backward(torch.ones_like(y_triton_b))
    grad_x_triton_b = x.grad.clone()
    x.grad.zero_()

    y_ref_b = F.linear(F.gelu(x), w, b)
    y_ref_b.backward(torch.ones_like(y_ref_b))
    grad_x_ref_b = x.grad.clone()

    print(f"GELULinear Fwd Diff: {torch.abs(y_triton_b - y_ref_b).max().item():.2e}")
    print(f"GELULinear GradX Diff: {torch.abs(grad_x_triton_b - grad_x_ref_b).max().item():.2e}")

if __name__ == "__main__":
    test_correctness()    
