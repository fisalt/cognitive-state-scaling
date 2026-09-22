#!/usr/bin/env python3
"""Combine independently evaluated MMLU task shards into one weighted score."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    subjects = {}
    for filename in args.inputs:
        payload = json.loads(Path(filename).read_text(encoding="utf-8"))
        for name, metrics in payload.get("results", {}).items():
            if not name.startswith("mmlu_"):
                continue
            if name in subjects:
                raise ValueError(f"Duplicate MMLU subject across shards: {name}")
            subjects[name] = metrics

    if len(subjects) != 57:
        raise ValueError(f"Expected 57 MMLU subjects, found {len(subjects)}")
    sample_count = sum(int(metrics["sample_len"]) for metrics in subjects.values())
    weighted_correct = sum(
        int(metrics["sample_len"]) * float(metrics["acc,none"])
        for metrics in subjects.values()
    )
    accuracy = weighted_correct / sample_count
    stderr = math.sqrt(accuracy * (1.0 - accuracy) / sample_count)
    result = {
        "checkpoint": "qwen3_multilevel8_slot128_step23000_merged",
        "task": "mmlu",
        "num_fewshot": 5,
        "subject_count": len(subjects),
        "sample_len": sample_count,
        "acc,none": accuracy,
        "acc_stderr,none": stderr,
        "subjects": dict(sorted(subjects.items())),
        "source_shards": [str(Path(name).resolve()) for name in args.inputs],
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "subjects"}, indent=2))


if __name__ == "__main__":
    main()
