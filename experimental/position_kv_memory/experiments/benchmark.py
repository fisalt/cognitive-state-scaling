"""Evaluate true 1M-row captures one KV head at a time. Run from the repository root."""
import csv
import os
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from position_kv import PositionBank, make_paths, CapacityError

N = 1_000_000
MIB = 1 << 20
torch.set_num_threads(1)
ROOT = Path(os.environ["CAPTURE_DIR"]) / str(N)
OUTPUT = Path(os.getenv("RESULTS_DIR", "results"))
OUTPUT.mkdir(exist_ok=True)
BUDGET = int(os.getenv("BUDGET_MIB", "224"))
LAYOUT = os.getenv("LAYOUT", "byte")


def reference(x, q):
    # Different arithmetic and decoder from the bank. Full scores, one query position.
    t = torch.tensor(q, dtype=torch.float64)
    logits = torch.empty(len(t), len(x), dtype=torch.float64)
    step = 32768

    def fp(rows):
        return torch.from_numpy(rows.copy()).view(torch.float8_e4m3fn).double()

    for i in range(0, len(x), step):
        logits[:, i : i + step] = t @ fp(x[i : i + step, :128]).T / (128**0.5)
    w = torch.softmax(logits, dim=1)
    out = torch.zeros_like(t)
    for i in range(0, len(x), step):
        out += w[:, i : i + step] @ fp(x[i : i + step, 128:])
    return out.numpy()


def trial(x, queries, width, layout, budget):
    bank = PositionBank(
        budget_bytes=budget * MIB,
        max_rows=1 << 20,
        page_rows=4096,
        index_bytes=width,
        layout=layout,
    )
    result = dict(index_bytes=width, layout=layout, budget_mib=budget)
    bad = bad_pos = covered = 0
    write_s = read_s = err = abs_max = 0.0
    try:
        for n, (q, expected) in queries.items():
            start = perf_counter()
            j = len(bank)
            # Supply explicit concatenated words at the last step and implicit addresses earlier.
            if n == N:
                bank.append_paths(
                    make_paths(x[j:n, :128], x[j:n, 128:], start=j, index_bytes=width)
                )
            else:
                bank.append(x[j:n, :128], x[j:n, 128:])
            write_s += perf_counter() - start
            start = perf_counter()
            actual = bank.attention(q, mode="concat")
            read_s += perf_counter() - start
            diff = np.linalg.norm(actual - expected, axis=-1)
            worst = float(
                (diff / np.maximum(np.linalg.norm(expected, axis=-1), 1.0e-30)).max()
            )
            if not np.isfinite(worst) or worst >= 1.0e-10:
                raise AssertionError((n, worst))
            err = max(err, worst)
            abs_max = max(abs_max, float(abs(actual - expected).max()))
            result[f"rel_{n}"] = worst
            result[f"bytes_{n}"] = bank.used_bytes
    except CapacityError:
        return {**result, "status": "capacity", "committed": len(bank)}
    for rows in bank.iter_paths():
        n = len(rows)
        bad += int(np.count_nonzero(rows[:, :256] != x[covered : covered + n]))
        pos = np.frombuffer(rows[:, 256:264].copy().tobytes(), dtype="<u8")
        bad_pos += int(np.count_nonzero(pos != np.arange(covered, covered + n)))
        bad_pos += int(np.count_nonzero(rows[:, 264:]))
        covered += n
    if bad or bad_pos or covered != N:
        raise AssertionError((bad, bad_pos, covered))
    # Equality at every position is a one-to-one, multiplicity-preserving matching.
    if os.getenv("SLOT_READ") == "1":
        q, ref = queries[N]
        t0 = perf_counter()
        out = bank.attention(q, mode="slots")
        result["slots_s_terminal"] = perf_counter() - t0
        delta = np.linalg.norm(out - ref, axis=1) / np.maximum(
            1.0e-30, np.linalg.norm(ref, axis=1)
        )
        result["slots_rel_terminal"] = float(delta.max())
        if not np.all(delta < 1.0e-10):
            raise AssertionError("slot read error")
    for a in [0, 255, 256, 4095, 4096, 65535, 65536, 524287, 999999]:
        p = np.concatenate((x[a], np.frombuffer(a.to_bytes(width, "little"), np.uint8)))
        if bank.log_mass(p) != 0:
            raise AssertionError("missing word")
        b = (a + 1) % N
        if np.array_equal(x[a], x[b]):
            raise AssertionError("need different negative")
        p[:256] = x[b]
        if not np.isneginf(bank.log_mass(p)):
            raise AssertionError("wrong association")
    return {
        **result,
        "status": "pass",
        "committed": covered,
        "bad_kv_bytes": bad,
        "bad_positions": bad_pos,
        "wrong_bindings_rejected": 9,
        "worst_rel": err,
        "max_abs": abs_max,
        "write_s": write_s,
        "read_s_all_queries": read_s,
    }


def head(idx):
    layer = idx // 8 + 1
    h = idx % 8
    tag = f"{layer:02d}_{h}"
    x = np.memmap(ROOT / f"h{tag}.bin", dtype=np.uint8, mode="r", shape=(N, 256))
    qlast = np.fromfile(ROOT / f"last{tag}.bin", dtype=np.float64).reshape(32, 4, 128)
    queries = {}
    for n in [65536, 500000, N - 1, N]:
        if n >= N - 1:
            q = qlast[n - N - 1]
        else:
            q = np.fromfile(ROOT / f"extraQ{tag}_{n}.bin", dtype=np.float64).reshape(
                4, 128
            )
        queries[n] = (q, reference(x[:n], q))
    for w in (16, 32):
        d = dict(layer=layer, head=h, **trial(x, queries, w, LAYOUT, BUDGET))
        with (OUTPUT / f"{LAYOUT}_{BUDGET}_{tag}_{w}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=d)
            writer.writeheader()
            writer.writerow(d)
        print(
            tag, w, d["status"], d.get("bytes_1000000"), d.get("worst_rel"), flush=True
        )


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=int(os.getenv("WORKERS", "8"))) as pool:
        list(pool.map(head, range(32)))
