from pathlib import Path
import shutil

from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import Qwen3Config

from modeling_qwen3_rsa_fast import Qwen3RSAFastForCausalLM


output = Path("RSA_fast_peft_save_smoke")
if output.exists():
    shutil.rmtree(output)

config = Qwen3Config(
    vocab_size=256,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
)
config.rsa_num_slots = 16
model = Qwen3RSAFastForCausalLM(config)
model = get_peft_model(
    model,
    LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "o_proj"],
        modules_to_save=["state0", "out_norm"],
        task_type="CAUSAL_LM",
    ),
)
model.save_pretrained(output)

with safe_open(output / "adapter_model.safetensors", framework="pt") as handle:
    keys = list(handle.keys())
state_keys = [key for key in keys if ".state0." in key]
norm_keys = [key for key in keys if ".out_norm." in key]
print(f"keys={len(keys)} state0={len(state_keys)} out_norm={len(norm_keys)}")
assert len(state_keys) == config.num_hidden_layers, state_keys
assert len(norm_keys) == config.num_hidden_layers, norm_keys
print("PEFT RSA save smoke: PASS")
