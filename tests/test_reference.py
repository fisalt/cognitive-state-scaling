import pytest
import torch

from cognitive_state_scaling import GPA, MVA, OEM, RecursiveSparseAttention


@pytest.fixture
def qkv():
    torch.manual_seed(7)
    values = [torch.randn(2, 5, 2, 8, requires_grad=True) for _ in range(3)]
    return values


@pytest.mark.parametrize("operator", [MVA(8, 2, levels=2, slots=4), GPA(8, 2, levels=2, slots=4)])
def test_slot_models_shape_and_grad(operator, qkv):
    q, k, v = qkv
    output, state = operator(q, k, v)
    assert output.shape == q.shape
    output.square().mean().backward()
    assert all(torch.isfinite(x.grad).all() for x in (q, k, v))
    assert operator.center.grad is not None
    assert torch.isfinite(operator.center.grad).all()
    assert state is not None


def test_rsa_streaming_equivalence(qkv):
    q, k, v = [x.detach() for x in qkv]
    model = RecursiveSparseAttention(8, 2, levels=2, slots=4).eval()
    full, _ = model(q, k, v)
    state = None
    pieces = []
    for t in range(q.shape[1]):
        output, state = model(q[:, t : t + 1], k[:, t : t + 1], v[:, t : t + 1], state=state)
        pieces.append(output)
    streamed = torch.cat(pieces, dim=1)
    torch.testing.assert_close(streamed, full, atol=2e-5, rtol=2e-5)


def test_oem_initial_memory_receives_gradient(qkv):
    q, k, v = qkv
    model = OEM(8, 2, levels=2, slots=4)
    output, _ = model(q, k, v)
    output.square().mean().backward()
    assert model.inner0[0].grad is not None
    assert model.outer0[0].grad is not None
    assert torch.isfinite(model.inner0[0].grad).all()
