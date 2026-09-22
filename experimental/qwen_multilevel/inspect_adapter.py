import sys

import torch
from safetensors import safe_open


path = sys.argv[1]
with safe_open(path, framework="pt") as handle:
    keys = list(handle.keys())
    nonfinite = sum(not torch.isfinite(handle.get_tensor(key)).all().item() for key in keys)
print("keys", len(keys))
print("state0", sum(".state0." in key for key in keys))
print("out_norm", sum(".out_norm." in key for key in keys))
print("decay_gate", sum(".decay_gate." in key for key in keys))
print("nonfinite", nonfinite)
print("state_examples", [key for key in keys if ".state0." in key][:2])
