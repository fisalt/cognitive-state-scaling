import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from modeling_qwen3_true_rsa import Qwen3TrueRSAForCausalLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--peft", action="store_true")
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
        rsa_chunk_size=128,
        use_cache=False,
    )
    model = Qwen3TrueRSAForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    if args.peft:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
            modules_to_save=["state0", "out_norm"], task_type="CAUSAL_LM",
        ))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ids = torch.randint(0, config.vocab_size, (1, args.seq_len), device="cuda")
    labels = ids.clone()

    times = []
    for step in range(args.steps):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        loss = model(input_ids=ids, labels=labels, use_cache=False).loss
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if step == 0:
            norms = sorted(
                ((p.grad.float().norm().item(), n) for n, p in model.named_parameters() if p.grad is not None),
                reverse=True,
            )
            print("top_grad_norms=" + repr(norms[:8]), flush=True)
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
