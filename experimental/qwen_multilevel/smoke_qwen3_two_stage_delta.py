import argparse
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from modeling_qwen3_two_stage_delta import Qwen3TwoStageDeltaForCausalLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--mode", default="gated")
    p.add_argument("--bridge", default="softmax")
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
        use_cache=False,
    )
    config.two_stage_delta_mode = args.mode
    config.two_stage_delta_bridge = args.bridge
    config.two_stage_delta_beta_init = 0.1
    config.two_stage_delta_decay_init = 0.01
    model = Qwen3TwoStageDeltaForCausalLM(config).to(device="cuda", dtype=torch.bfloat16).train()
    if args.peft:
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
            modules_to_save=["state0", "out_norm", "delta_controls"], task_type="CAUSAL_LM",
        ))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    ids = torch.randint(0, config.vocab_size, (1, args.seq_len), device="cuda")
    times = []
    for step in range(args.steps):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        loss = model(input_ids=ids, labels=ids, use_cache=False).loss
        loss.backward()
        grads = [(n, p.grad.float().norm().item()) for n, p in model.named_parameters() if p.grad is not None]
        assert torch.isfinite(loss) and all(math_isfinite(x) for _, x in grads)
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).float().item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - begin)
        print(
            f"step={step} loss={loss.item():.6f} preclip_grad={total_norm:.6f} "
            f"max_param_grad={max(x for _, x in grads):.6f} sec={times[-1]:.4f}",
            flush=True,
        )
    stable = times[2:] if len(times) > 2 else times
    print(f"mean_stable_sec={sum(stable)/len(stable):.6f}")


def math_isfinite(value):
    return value == value and abs(value) != float("inf")


if __name__ == "__main__":
    main()
