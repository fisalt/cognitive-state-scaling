import argparse

import torch
from safetensors import safe_open


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()
    selected = ("slots.center", "controls.A_log", "controls.dt_bias",
                "controls.beta_bias", "controls.beta_weight",
                "controls.decay_weight", "state0.inner", "state0.outer")
    for path in args.paths:
        bad = []
        maxima = []
        groups = {part: [] for part in selected}
        print(f"CHECKPOINT {path}")
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                tensor = handle.get_tensor(name)
                finite = torch.isfinite(tensor)
                if not bool(finite.all()):
                    bad.append((name, int((~finite).sum()), tensor.numel()))
                if any(part in name for part in selected):
                    value = tensor.float()
                    maxima.append((value.abs().max().item(), value.min().item(),
                                   value.max().item(), name))
                    for part in selected:
                        if part in name:
                            groups[part].append((value.abs().max().item(),
                                                 value.square().mean().sqrt().item(), name))
        print("nonfinite", bad[:20], "count", len(bad))
        for maximum, minimum, upper, name in sorted(maxima, reverse=True)[:40]:
            print(f"{name}: absmax={maximum:.7g} min={minimum:.7g} max={upper:.7g}")
        print("GROUP MAXIMA")
        for part, rows in groups.items():
            if rows:
                maximum = max(row[0] for row in rows)
                rms = max(row[1] for row in rows)
                print(f"{part}: absmax={maximum:.7g} max_tensor_rms={rms:.7g}")


if __name__ == "__main__":
    main()
