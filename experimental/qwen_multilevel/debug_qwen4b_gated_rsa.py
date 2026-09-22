import argparse

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig

from modeling_qwen3_gated_rsa_fast import Qwen3GatedRSAFastForCausalLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--backward", action="store_true")
    p.add_argument("--peft", action="store_true")
    args = p.parse_args()
    cfg = AutoConfig.from_pretrained("Qwen/Qwen3-4B", cache_dir="./")
    cfg.use_cache = False
    model = Qwen3GatedRSAFastForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B", config=cfg, cache_dir="./",
        torch_dtype=torch.bfloat16, ignore_mismatched_sizes=True,
    ).cuda()
    if args.peft:
        model = get_peft_model(
            model,
            LoraConfig(
                r=4,
                lora_alpha=8,
                target_modules=["q_proj", "k_proj", "o_proj"],
                modules_to_save=["state0", "out_norm", "decay_gate"],
                task_type="CAUSAL_LM",
            ),
        )

    def hook(index):
        def report(module, inputs, output):
            x = output[0].detach().float()
            print(
                f"attn[{index:02d}] finite={torch.isfinite(x).all().item()} "
                f"rms={x.nan_to_num().square().mean().sqrt().item():.6g} "
                f"max={x.nan_to_num().abs().max().item():.6g}", flush=True,
            )
        return report

    def prehook(index):
        def report(module, args, kwargs):
            x = kwargs.get("hidden_states", args[0] if args else None).detach().float()
            print(
                f"pre [{index:02d}] finite={torch.isfinite(x).all().item()} "
                f"rms={x.nan_to_num().square().mean().sqrt().item():.6g} "
                f"max={x.nan_to_num().abs().max().item():.6g}", flush=True,
            )
        return report

    core = model.base_model.model if args.peft else model
    for i, layer in enumerate(core.model.layers):
        state_module = layer.self_attn.state0
        if hasattr(state_module, "modules_to_save"):
            state_module = state_module.modules_to_save[model.active_adapter]
        s = state_module.weight.detach().float()
        print(
            f"state[{i:02d}] finite={torch.isfinite(s).all().item()} "
            f"rms={s.nan_to_num().square().mean().sqrt().item():.6g} "
            f"max={s.nan_to_num().abs().max().item():.6g}", flush=True,
        )
        decay_module = layer.self_attn.decay_gate
        if hasattr(decay_module, "modules_to_save"):
            decay_module = decay_module.modules_to_save[model.active_adapter]
        A = decay_module.A_log.detach().float().exp()
        dt = torch.nn.functional.softplus(decay_module.dt_bias.detach().float())
        print(
            f"gate [{i:02d}] finite={torch.isfinite(A).all().item() and torch.isfinite(dt).all().item()} "
            f"A=({A.min().item():.4g},{A.max().item():.4g}) "
            f"dt=({dt.min().item():.4g},{dt.max().item():.4g})", flush=True,
        )
        layer.self_attn.register_forward_pre_hook(prehook(i), with_kwargs=True)
        layer.self_attn.register_forward_hook(hook(i))
    ids = torch.randint(0, cfg.vocab_size, (1, args.seq_len), device="cuda")
    model.train(args.backward)
    out = model(input_ids=ids, labels=ids, use_cache=False)
    logits = out.logits.detach().float()
    print(
        f"logits finite={torch.isfinite(logits).all().item()} "
        f"loss={out.loss.item()} loss_finite={torch.isfinite(out.loss).item()}", flush=True,
    )
    if args.backward:
        out.loss.backward()
        bad = []
        for name, param in model.named_parameters():
            if param.grad is not None and not torch.isfinite(param.grad).all():
                bad.append(name)
        print(f"bad_grad_count={len(bad)} first={bad[:10]}", flush=True)


if __name__ == "__main__":
    main()
