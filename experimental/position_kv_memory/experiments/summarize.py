"""Summarize the position-indexed experiments and audit coverage."""
from pathlib import Path
import csv
import os
import statistics


def read(p):
    with p.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def collect(folder):
    if (folder / "measurements.csv").exists():
        return read(folder / "measurements.csv")
    rows = []
    for pattern in ("bits_*_??_?_*.csv", "byte_*_??_?_*.csv"):
        for p in sorted(folder.glob(pattern)):
            (row,) = read(p)
            rows.append(row)
    if not rows:
        raise ValueError("no per-head measurements")
    return rows


def audit(rows, limits):
    expected = {(l, h) for l in range(1, 5) for h in range(8)}

    def check_group(g):
        ids = {(int(a["layer"]), int(a["head"])) for a in g}
        if len(g) != len(ids) or ids != expected:
            raise ValueError("missing or duplicate heads")

    summary = []
    for width in (16, 32):
        g = [r for r in limits if int(r["index_bytes"]) == width]
        check_group(g)
        assert all(
            int(r["same_adjacent_counts"]) == 1 and int(r["spurious_rejected"]) == 2
            for r in g
        )
        lengths = [int(r["last_complete_prefix"]) for r in g]
        print("Strict", width, "bytes", min(lengths), max(lengths))
        for layout, budget in [("byte", 196), ("byte", 224), ("bits", 224)]:
            g = [
                r
                for r in rows
                if int(r["index_bytes"]) == width
                and r["layout"] == layout
                and int(r["budget_mib"]) == budget
            ]
            check_group(g)
            for r in g:
                assert r["status"] == "pass" and int(r["committed"]) == 1000000
                assert int(r["bad_positions"]) == int(r["bad_kv_bytes"]) == 0
                assert int(r["wrong_bindings_rejected"]) == 9
                assert float(r["worst_rel"]) < 1.0e-10
                assert int(r["bytes_1000000"]) <= budget * 2**20
                assert float(r["worst_rel"]) == max(
                    float(r[f"rel_{t}"]) for t in (65536, 500000, 999999, 1000000)
                )
                if budget == 196:
                    assert float(r["slots_rel_terminal"]) < 1.0e-10
            sizes = [int(r["bytes_1000000"]) / 2**20 for r in g]
            peak = max(float(r["worst_rel"]) for r in g)
            slot = (
                max(float(r["slots_rel_terminal"]) for r in g)
                if budget == 196
                else None
            )
            summary.append(
                (
                    width,
                    layout,
                    budget,
                    min(sizes),
                    statistics.mean(sizes),
                    max(sizes),
                    peak,
                    slot,
                )
            )
    return summary


if __name__ == "__main__":
    folder = Path(os.getenv("RESULTS_DIR", "evidence"))
    summary = audit(collect(folder), read(folder / "limits.csv"))
    for line in summary:
        print(*line)

    matched = read(folder / "matched.csv")
    assert {
        (int(r["layer"]), int(r["head"]), int(r["index_bytes"])) for r in matched
    } == {(l, h, b) for l in range(1, 5) for h in range(8) for b in (16, 32)}
    assert len(matched) == 64 and all(int(r["compared"]) == 512 for r in matched)
    print(
        "Different FP64 words",
        sum(int(r["unequal_fp64"]) for r in matched),
        "out of",
        sum(int(r["compared"]) for r in matched),
    )
