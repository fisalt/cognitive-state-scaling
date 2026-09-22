import torch
import torch.nn.functional as F
import triton
import triton.language as tl

# ========== GELU 的 Triton 实现（tanh 近似）==========
@triton.jit
def gelu_tanh(x):
    sqrt_2_pi = 0.7978845608028654
    coeff = 0.044715
    x3 = x * x * x
    inner = sqrt_2_pi * (x + coeff * x3)
    return 0.5 * x * (1.0 + tl.extra.cuda.libdevice.tanh(inner))

# ========== 算子 A: F.gelu(Linear(x)) = LinearGELU ==========
@triton.jit
def linear_gelu_fwd_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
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
        k_off = k * BLOCK_K
        k_mask = rk < (K - k_off)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + (k_off + rk[None, :]) * stride_xk,
                    mask=(rm[:, None] < M) & (k_mask[None, :]), other=0.0)
        # 权重 w 形状 [N, K]，加载为 [K, N] 用于乘法
        w = tl.load(w_ptr + rn[None, :] * stride_wn + (k_off + rk[:, None]) * stride_wk,
                    mask=(rn[None, :] < N) & (k_mask[:, None]), other=0.0)
        acc += tl.dot(x, w)
    if b_ptr is not None:
        bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
        acc += bias[None, :]
    y = gelu_tanh(acc)
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn, y,
             mask=(rm[:, None] < M) & (rn[None, :] < N))

def linear_gelu_fwd(x, weight, bias):
    x_flat = x.reshape(-1, x.shape[-1])
    M, K = x_flat.shape
    N = weight.shape[0]
    y_flat = torch.empty(M, N, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    linear_gelu_fwd_kernel[grid](
        x_flat, weight, bias, y_flat,
        M, N, K,
        x_flat.stride(0), x_flat.stride(1),
        weight.stride(0), weight.stride(1),
        y_flat.stride(0), y_flat.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    return y_flat.reshape(*x.shape[:-1], N)

class LinearGELU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight, bias)
        return linear_gelu_fwd(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        # 使用 PyTorch 的自动微分，保证梯度正确性
        with torch.enable_grad():
            x_ = x.detach().requires_grad_(True)
            w_ = weight.detach().requires_grad_(True)
            b_ = bias.detach().requires_grad_(True) if bias is not None else None
            out = F.gelu(x_ @ w_.t() + b_)
            out.backward(grad_output)
            return x_.grad, w_.grad, b_.grad

# ========== 算子 B: Linear(F.gelu(x)) = GELULinear ==========
@triton.jit
def gelu_linear_fwd_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr,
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
        k_off = k * BLOCK_K
        k_mask = rk < (K - k_off)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + (k_off + rk[None, :]) * stride_xk,
                    mask=(rm[:, None] < M) & (k_mask[None, :]), other=0.0)
        x_gelu = gelu_tanh(x)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + (k_off + rk[:, None]) * stride_wk,
                    mask=(rn[None, :] < N) & (k_mask[:, None]), other=0.0)
        acc += tl.dot(x_gelu, w)
    if b_ptr is not None:
        bias = tl.load(b_ptr + rn, mask=rn < N, other=0.0)
        acc += bias[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :] * stride_yn, acc,
             mask=(rm[:, None] < M) & (rn[None, :] < N))

def gelu_linear_fwd(x, weight, bias):
    x_flat = x.reshape(-1, x.shape[-1])
    M, K = x_flat.shape
    N = weight.shape[0]
    y_flat = torch.empty(M, N, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    gelu_linear_fwd_kernel[grid](
        x_flat, weight, bias, y_flat,
        M, N, K,
        x_flat.stride(0), x_flat.stride(1),
        weight.stride(0), weight.stride(1),
        y_flat.stride(0), y_flat.stride(1),
        BLOCK_M=64, BLOCK_N=64, BLOCK_K=32,
    )
    return y_flat.reshape(*x.shape[:-1], N)

class GELULinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight, bias)
        return gelu_linear_fwd(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        x, weight, bias = ctx.saved_tensors
        with torch.enable_grad():
            x_ = x.detach().requires_grad_(True)
            w_ = weight.detach().requires_grad_(True)
            b_ = bias.detach().requires_grad_(True) if bias is not None else None
            out = F.linear(F.gelu(x_), w_, b_)
            out.backward(grad_output)
            return x_.grad, w_.grad, b_.grad

# ========== 测试 ==========
def test_linear_gelu():
    torch.manual_seed(42)
    B, H, T, K, N = 2, 4, 128, 64, 128
    device = 'cuda'
    dtype = torch.float32

    x = torch.randn(B, H, T, K, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(N, K, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(N, device=device, dtype=dtype, requires_grad=True)

    y_tri = LinearGELU.apply(x, w, b)
    loss_tri = y_tri.sum()
    loss_tri.backward()
    grad_x_tri = x.grad.clone()
    grad_w_tri = w.grad.clone()
    grad_b_tri = b.grad.clone()
    x.grad.zero_(); w.grad.zero_(); b.grad.zero_()

    y_ref = F.gelu(x @ w.t() + b)
    loss_ref = y_ref.sum()
    loss_ref.backward()
    grad_x_ref = x.grad.clone()
    grad_w_ref = w.grad.clone()
    grad_b_ref = b.grad.clone()

    atol, rtol = 1e-5, 1e-5
    print("LinearGELU:")
    print(f"  Fwd max diff: {torch.abs(y_tri - y_ref).max().item():.2e}")
    print(f"  GradX max diff: {torch.abs(grad_x_tri - grad_x_ref).max().item():.2e}")
    print(f"  GradW max diff: {torch.abs(grad_w_tri - grad_w_ref).max().item():.2e}")
    print(f"  GradB max diff: {torch.abs(grad_b_tri - grad_b_ref).max().item():.2e}")

def test_gelu_linear():
    torch.manual_seed(42)
    B, H, T, K, N = 2, 4, 128, 64, 128
    device = 'cuda'
    dtype = torch.float32

    x = torch.randn(B, H, T, K, device=device, dtype=dtype, requires_grad=True)
    w = torch.randn(N, K, device=device, dtype=dtype, requires_grad=True)
    b = torch.randn(N, device=device, dtype=dtype, requires_grad=True)

    y_tri = GELULinear.apply(x, w, b)
    loss_tri = y_tri.sum()
    loss_tri.backward()
    grad_x_tri = x.grad.clone()
    grad_w_tri = w.grad.clone()
    grad_b_tri = b.grad.clone()
    x.grad.zero_(); w.grad.zero_(); b.grad.zero_()

    y_ref = F.gelu(x) @ w.t() + b
    loss_ref = y_ref.sum()
    loss_ref.backward()
    grad_x_ref = x.grad.clone()
    grad_w_ref = w.grad.clone()
    grad_b_ref = b.grad.clone()

    atol, rtol = 1e-5, 1e-5
    print("GELULinear:")
    print(f"  Fwd max diff: {torch.abs(y_tri - y_ref).max().item():.2e}")
    print(f"  GradX max diff: {torch.abs(grad_x_tri - grad_x_ref).max().item():.2e}")
    print(f"  GradW max diff: {torch.abs(grad_w_tri - grad_w_ref).max().item():.2e}")
    print(f"  GradB max diff: {torch.abs(grad_b_tri - grad_b_ref).max().item():.2e}")

if __name__ == "__main__":
    test_linear_gelu()
    test_gelu_linear()