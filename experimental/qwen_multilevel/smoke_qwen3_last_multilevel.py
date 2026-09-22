import torch
import transformers

from modeling_qwen3_multi_level_two_stage_delta import (
    Qwen3MultiLevelTwoStageDeltaAttention,
    Qwen3MultiLevelTwoStageDeltaForCausalLM,
)
from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


path = "/home/wangning/rsa2_qwen3/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c"
config = transformers.AutoConfig.from_pretrained(path)
config.multi_delta_replace_layers = "-1"
config.multi_delta_levels = 8
config.multi_delta_slot_sizes = ",".join(["128"] * 8)
config.multi_delta_mode = "gated"
config.multi_delta_execution = "loop"
config.multi_delta_activation_checkpointing = True
config.multi_delta_direct_residual = True
config.multi_delta_backward_scale = 1.0
config.use_cache = False
model, loading = Qwen3MultiLevelTwoStageDeltaForCausalLM.from_pretrained(
    path, config=config, torch_dtype=torch.bfloat16,
    ignore_mismatched_sizes=True, output_loading_info=True)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    for module in model.modules():
        if isinstance(module, MultiLevelTwoStageDeltaAttention):
            module.reset_stable_parameters()
        elif isinstance(module, Qwen3MultiLevelTwoStageDeltaAttention):
            with torch.no_grad():
                module.out_norm.weight.fill_(1.0)

replaced = [
    name for name, module in model.named_modules()
    if isinstance(module, Qwen3MultiLevelTwoStageDeltaAttention)
]
native = [
    name for name, module in model.named_modules()
    if module.__class__.__module__.startswith("transformers.models.qwen3")
    and module.__class__.__name__ == "Qwen3DecoderLayer"
]
print({
    "replaced": replaced,
    "native_decoder_count": len(native),
    "missing_count": len(loading["missing_keys"]),
    "unexpected_count": len(loading["unexpected_keys"]),
}, flush=True)
assert replaced == [f"model.layers.{config.num_hidden_layers - 1}.self_attn"]
assert len(native) == config.num_hidden_layers - 1

for parameter in model.parameters():
    parameter.requires_grad_(False)
for parameter in model.model.layers[-1].self_attn.parameters():
    parameter.requires_grad_(True)
model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False})
model.cuda().train()
ids = torch.randint(0, config.vocab_size, (1, 64), device="cuda")
result = model(input_ids=ids, labels=ids, use_cache=False)
print({"loss": result.loss.item(), "finite_loss": bool(torch.isfinite(result.loss))}, flush=True)
result.loss.backward()
finite = all(
    parameter.grad is None or torch.isfinite(parameter.grad).all()
    for parameter in model.parameters() if parameter.requires_grad)
print({"finite_grads": finite}, flush=True)
assert torch.isfinite(result.loss) and finite
