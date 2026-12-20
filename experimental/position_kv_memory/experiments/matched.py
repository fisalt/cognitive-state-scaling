"""Same-order numerical control. Compare against raw FP8 with a PyTorch decoder."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os
import csv
import numpy as np
import torch
from position_kv import PositionBank

torch.set_num_threads(1)
N = 1_000_000
B = 4096


def raw_stream(x, q):
    # Separate E4M3FN decoder. Match page size, GEMM widths and reduction order.
    lut = (
        torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    )
    z = np.zeros((len(q), 1))
    m = np.full_like(z, -np.inf)
    a = np.zeros_like(q)
    for i in range(0, len(x), B):
        rows = x[i : i + B]
        k = lut[rows[:, :128]]
        v = lut[rows[:, 128:]]
        scores = (q @ k.T) / np.sqrt(128.0)
        top = np.maximum(m, scores.max(axis=1, keepdims=True))
        scale = np.exp(m - top)
        w = np.exp(scores - top)
        a = a * scale + w @ v
        z = z * scale + w.sum(axis=1, keepdims=True)
        m = top
    return a / z


def run(idx):
    layer, h = idx // 8 + 1, idx % 8
    d = Path(os.environ["CAPTURE_DIR"]) / str(N)
    x = np.memmap(d / f"h{layer:02d}_{h}.bin", mode="r", dtype=np.uint8, shape=(N, 256))
    q = np.fromfile(d / f"extraQ{layer:02d}_{h}_{N}.bin", dtype=np.float64).reshape(
        4, 128
    )
    ref = raw_stream(x, q)
    rows = []
    for width in (16, 32):
        bank = PositionBank(
            budget_bytes=196 << 20, max_rows=1 << 20, index_bytes=width, page_rows=B
        )
        bank.append(x[:, :128], x[:, 128:])
        out = bank.attention(q, mode="direct")
        rows.append(
            dict(
                layer=layer,
                head=h,
                index_bytes=width,
                compared=ref.size,
                unequal_fp64=int(
                    np.count_nonzero(ref.view(np.uint64) != out.view(np.uint64))
                ),
                max_abs=float(abs(ref - out).max()),
            )
        )
        del bank
    return rows


if __name__ == "__main__":
    d = Path(os.getenv("RESULTS_DIR", "results"))
    d.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", "8"))) as pool:
        rows = [v for group in pool.map(run, range(32)) for v in group]
    with (d / "matched.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(
        "Different FP64 words",
        sum(a["unequal_fp64"] for a in rows),
        "out of",
        sum(a["compared"] for a in rows),
    )
