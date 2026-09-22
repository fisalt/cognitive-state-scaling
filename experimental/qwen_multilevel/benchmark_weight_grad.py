import torch

from fused_hasq_bridge import _triton_weight_grad


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    n = 8192 * 32
    for o, k in [(64, 64), (128, 64), (64, 128)]:
        dy = torch.randn(n, o, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(n, k, device="cuda", dtype=torch.bfloat16)
        w = torch.empty(o, k, device="cuda", dtype=torch.bfloat16)
        a = _triton_weight_grad(dy, x, w)
        b = dy.T @ x
        cos = torch.nn.functional.cosine_similarity(
            a.float().flatten(), b.float().flatten(), dim=0).item()
        print((o, k), "cos", cos,
              "triton_ms", bench(lambda: _triton_weight_grad(dy, x, w)),
              "cublas_ms", bench(lambda: dy.T @ x))


if __name__ == "__main__":
    main()
