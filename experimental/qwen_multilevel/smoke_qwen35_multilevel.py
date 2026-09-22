import torch
import transformers

from modeling_qwen3_5_multi_level_delta import (
    Qwen3_5MultiLevelAttention,
    Qwen3_5MultiLevelForCausalLM,
    freeze_except_replaced_attention,
)
from multi_level_two_stage_delta_attention import MultiLevelTwoStageDeltaAttention


path = "/home/wangning/rsa2_qwen3/Qwen3.5-4B-Base"
root = transformers.AutoConfig.from_pretrained(path)
config = root.text_config
config.multi_delta_levels = 8
config.multi_delta_slot_sizes = ",".join(["128"] * 8)
config.multi_delta_mode = "gated"
config.multi_delta_execution = "loop"
config.multi_delta_activation_checkpointing = True
config.multi_delta_direct_residual = True
config.multi_delta_backward_scale = 1.0
config.use_cache = False
model, loading = Qwen3_5MultiLevelForCausalLM.from_pretrained(
    path,
    config=config,
    torch_dtype=torch.bfloat16,
    ignore_mismatched_sizes=True,
    key_mapping={r"^model\.language_model\.": "model."},
    output_loading_info=True,
)
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(42)
    for module in model.modules():
        if isinstance(module, MultiLevelTwoStageDeltaAttention):
            module.reset_stable_parameters()
        elif isinstance(module, Qwen3_5MultiLevelAttention):
            with torch.no_grad():
                module.out_norm.weight.zero_()

replaced = freeze_except_replaced_attention(model)
linear = [
    name for name, module in model.named_modules()
    if module.__class__.__name__ == "Qwen3_5GatedDeltaNet"
]
trainable = [name for name, parameter in model.named_parameters()
             if parameter.requires_grad]
bad_trainable = [name for name in trainable if ".self_attn." not in name]
print({
    "replaced_count": len(replaced),
    "linear_count": len(linear),
    "replaced": replaced,
    "missing_count": len(loading["missing_keys"]),
    "unexpected_count": len(loading["unexpected_keys"]),
    "bad_trainable": bad_trainable,
    "trainable_parameters": sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad),
}, flush=True)
assert len(replaced) == 8
assert len(linear) == 24
assert not bad_trainable

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False})
model.cuda().train()
input_ids = torch.randint(0, config.vocab_size, (1, 64), device="cuda")
result = model(input_ids=input_ids, labels=input_ids, use_cache=False)
print({"loss": result.loss.item(), "finite_loss": bool(torch.isfinite(result.loss))}, flush=True)
result.loss.backward()
finite_grads = all(
    parameter.grad is None or torch.isfinite(parameter.grad).all()
    for parameter in model.parameters() if parameter.requires_grad)
nonzero_grads = sum(
    parameter.grad is not None and bool(parameter.grad.abs().max() > 0)
    for parameter in model.parameters() if parameter.requires_grad)
print({"finite_grads": finite_grads, "nonzero_grad_tensors": nonzero_grads}, flush=True)
assert torch.isfinite(result.loss)
assert finite_grads and nonzero_grads > 0
