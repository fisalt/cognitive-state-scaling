import argparse
import time

import torch
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from modeling_qwen3_gated_rsa_fast import Qwen3GatedRSAFastForCausalLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--layers", type=int, default=2)
    args = p.parse_args()
    config = Qwen3Config(
        vocab_size=4096,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=args.layers,
        num_attention_heads=8,
        num_key_value_heads=4,
        head_dim=64,
        max_position_embeddings=max(2048, args.seq_len),
        layer_types=["full_attention"] * args.layers,
        attention_bias=False,
        rsa_num_slots=32,
        use_cache=False,
    )
    model = Qwen3GatedRSAFastForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, config.vocab_size, (1, args.seq_len), device="cuda")
    labels = ids.clone()

    times = []
    for step in range(args.steps):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        gate_grads = [p.grad for n, p in model.named_parameters() if "decay_gate" in n and p.grad is not None]
        assert gate_grads and all(torch.isfinite(g).all() for g in gate_grads)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - begin
        times.append(elapsed)
        print(f"step={step} loss={loss.item():.6f} sec={elapsed:.4f}", flush=True)
    stable = times[2:] if len(times) > 2 else times
    print(f"mean_stable_sec={sum(stable)/len(stable):.6f}")


if __name__ == "__main__":
    main()
