"""Run every reference operator on a tiny sequence."""

import torch

from cognitive_state_scaling import GPA, MVA, OEM, RecursiveSparseAttention


def main() -> None:
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 16, 4, 32) for _ in range(3))
    models = {
        "MVA": MVA(32, 4, levels=2, slots=16),
        "GPA": GPA(32, 4, levels=3, slots=16),
        "RSA": RecursiveSparseAttention(32, 4, levels=4, slots=16),
        "OEM": OEM(32, 4, levels=4, slots=16),
    }
    for name, model in models.items():
        output, state = model(q, k, v)
        print(f"{name:>3}: output={tuple(output.shape)}, state={type(state).__name__}")


if __name__ == "__main__":
    main()
