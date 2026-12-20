"""Measure the first rejected page at a strict byte limit, and test adjacency ambiguity."""
from collections import Counter
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import os
import numpy as np
from position_kv import PositionBank, CapacityError, make_paths


def adjacency(p, q):
    return tuple(
        Counter(((p[j], p[j + 1]), (q[j], q[j + 1]))) for j in range(len(p) - 1)
    )


def audit(idx):
    layer, h = idx // 8 + 1, idx % 8
    f = Path(os.environ["CAPTURE_DIR"]) / "1000000" / f"h{layer:02d}_{h}.bin"
    x = np.memmap(f, dtype=np.uint8, mode="r", shape=(1000000, 256))
    # With the same terminal V byte a swap preserves every adjacent count.
    seen = {}
    for b, row in enumerate(x):
        a = seen.setdefault(int(row[-1]), b)
        if not np.array_equal(row, x[a]):
            break
    else:
        raise AssertionError("no witness")
    out = []
    for w in (16, 32):
        levels = 256 + w
        budget = levels * 256 * levels
        bank = PositionBank(budget_bytes=budget, max_rows=1 << 20, index_bytes=w)
        for i in range(0, len(x), 4096):
            try:
                bank.append(x[i : i + 4096, :128], x[i : i + 4096, 128:])
            except CapacityError:
                if len(bank) != i:
                    raise AssertionError("partial commit")
                break
        if b >= len(bank):
            raise AssertionError("witness outside committed prefix")
        p, q = (
            make_paths(x[t : t + 1, :128], x[t : t + 1, 128:], start=t, index_bytes=w)[
                0
            ]
            for t in (a, b)
        )
        r, s = p.copy(), q.copy()
        r[256:] = q[256:]
        s[256:] = p[256:]
        if adjacency(p, q) != adjacency(r, s):
            raise AssertionError("different adjacency counts")
        if [bank.path_mass(t) for t in (p, q, r, s)] != [1, 1, 0, 0]:
            raise AssertionError("incorrect joint masses")
        out.append(
            dict(
                layer=layer,
                head=h,
                index_bytes=w,
                budget_bytes=budget,
                last_complete_prefix=len(bank),
                first_row=a,
                second_row=b,
                same_adjacent_counts=1,
                spurious_rejected=2,
            )
        )
    return out


if __name__ == "__main__":
    out = Path(os.getenv("RESULTS_DIR", "results"))
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [item for group in pool.map(audit, range(32)) for item in group]
    with (out / "limits.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
