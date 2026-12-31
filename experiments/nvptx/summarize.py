#!/usr/bin/env python3
"""Recompute aggregate numbers from the benchmark's original timing files."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from benchmark import LENGTHS, ORDER


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def timing(rows):
    # A short retrieval answer can arrive in a single SSE event.
    # Report latency only when there is no useful decode interval.
    seconds = sum(r["decode_s"] for r in rows)
    rate = None
    if rows[0]["lane"] not in ("prefix", "documents"):
        if seconds <= 0:
            raise ValueError(f"No timed decode in {rows[0]['lane']}")
        rate = sum(r["generated"] - 1 for r in rows) / seconds
    return {
        "ttft_ms": median(r["ttft_ms"] for r in rows),
        "decode_tps": rate,
        "wall_ms": 1000 * mean(r["wall_s"] for r in rows),
    }


def http(folder):
    runs = []
    reference = None
    for i, k in enumerate(ORDER):
        path = folder / f"{i}{k}.jsonl"
        rows = read(path)
        signatures = [
            {key: v for key, v in r.items() if key not in ("ttft_ms", "decode_s", "wall_s")}
            for r in rows
        ]
        if reference is None:
            reference = signatures
        unique = {(row["lane"], row["name"]) for row in rows}
        if len(rows) != 50 or len(unique) != len(rows) or signatures != reference:
            raise ValueError(f"Response, count or order mismatch in {path}")
        runs.append(rows)
    stats = {}
    for label, kind in (("cuda", "A"), ("blood", "B")):
        selected = [r for r, k in zip(runs, ORDER) if k == kind]
        totals = [sum(r["wall_s"] for r in batch) for batch in selected]
        rows = [r for batch in selected for r in batch]
        lanes = dict.fromkeys(r["lane"] for r in rows)
        stats[label] = {
            "seconds": totals,
            "mean_s": mean(totals),
            "lanes": {lane: timing([r for r in rows if r["lane"] == lane]) for lane in lanes},
            "cases": [timing(list(batch)) for batch in zip(*selected)],
        }
    return {"requests": reference, **stats}


def prefill(folder):
    times = defaultdict(lambda: {"cuda": [], "blood": []})
    winners = {}
    for i, k in enumerate(ORDER):
        label, exe = ("cuda", "ref_prefill") if k == "A" else ("blood", "blood_prefill")
        path = folder / f"{i}-{exe}.out"
        seen = []
        for line in path.read_text().splitlines():
            if not line.startswith("prefill "):
                continue
            r, n, ns, token = map(int, line.split()[1:])
            if winners.setdefault(n, token) != token or ns <= 0:
                raise ValueError(line)
            seen.append((r, n))
            if r > 0:
                times[n][label].append(ns)
        if seen != [(r, n) for r in range(3) for n in LENGTHS]:
            raise ValueError(f"Wrong prefill sequence in {path}")
    return [
        {"tokens": n, **{k: n * 1e9 / median(v) for k, v in by_build.items()}}
        for n, by_build in times.items()
    ]


def decode(folder):
    data = {}
    target = None
    for mode in ("greedy", "target", "fixed", "adaptive", "cache"):
        suite = "greedy" if mode == "greedy" else "spec"
        groups = defaultdict(list)
        signatures = None
        for i, tag in enumerate(("ref", "blood", "blood", "ref")):
            path = folder / mode / f"{i:02d}-{tag}_{suite}.jsonl"
            batch = read(path)
            sequence = [(r["rep"], r["case"]) for r in batch]
            if sequence != [(r, j) for r in range(4) for j in range(6 if mode == "cache" else 5)]:
                raise ValueError(f"Unexpected request sequence in {path}")
            sig = [{k: v for k, v in r.items() if k not in ("first_ns", "decode_ns")} for r in batch]
            if signatures is None:
                signatures = sig
            if sig != signatures:
                raise ValueError(f"Output mismatch in {path}")
            groups["cuda" if tag == "ref" else "blood"].extend(r for r in batch if r["rep"])

        def speed(rows):
            return sum(x["generated"] - 1 for x in rows) * 1e9 / sum(x["decode_ns"] for x in rows)

        ids = [(x["prompt"], x["generated"], x["ids_hash"]) for x in batch]
        if mode == "target":
            target = ids
        if mode in ("fixed", "adaptive") and ids != target:
            raise ValueError(f"Drafting changed the chunked target output in {mode}")
        sample = [x for x in batch if x["rep"] == 1]
        data[mode] = {k: speed(v) for k, v in groups.items()}
        for key in ("generated", "accepted", "steps", "verified", "reused"):
            data[mode][key] = sum(x.get(key, 0) for x in sample)
    return data


def kernels(folder):
    groups = []
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise ValueError(f"Missing kernel timing files in {folder}")
    for path in paths:
        times = defaultdict(lambda: defaultdict(list))
        passes = defaultdict(list)
        with path.open() as samples:
            for r in csv.DictReader(samples):
                key = (r["op"], int(r["rows"]), int(r["cols"]))
                elapsed = float(r["us"])
                if not math.isfinite(elapsed) or elapsed <= 0:
                    raise ValueError(f"Invalid duration in {path}")
                variant = r["variant"]
                passes[key, variant].append(int(r["pass"]))
                times[key][variant].append(elapsed)
        for (op, m, n), measurements in times.items():
            expected = list(range(len(measurements["cuda"])))
            if (
                not expected
                or len(measurements) < 2
                or any(passes[(op, m, n), variant] != expected for variant in measurements)
            ):
                raise ValueError(f"Unbalanced timings in {path}")
            entry = {
                "group": path.stem,
                "operation": op,
                "rows": m,
                "size": n,
                "us": {k: median(v) for k, v in measurements.items()},
            }
            groups.append(entry)
    return groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="Parent directory of http, prefill, decode and kernels")
    p.add_argument("--json", action="store_true", help="Include individual request and kernel results")
    args = p.parse_args()
    results = {
        "http": http(args.run / "http"),
        "prefill": prefill(args.run / "prefill"),
        "decode": decode(args.run / "decode"),
        "kernels": kernels(args.run / "kernels"),
    }
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    a, b = (results["http"][key] for key in ("cuda", "blood"))

    def row(name, x, y):
        print(f"{name:<30} {x:>10.2f} {y:>10.2f} {100 * (y / x - 1):>+8.2f}%")

    print(f"{'Metric':<30} {'CUDA':>10} {'Blood':>10} {'Change':>9}")
    row("HTTP time per pass (s)", a["mean_s"], b["mean_s"])
    for lane in a["lanes"]:
        x, y = a["lanes"][lane], b["lanes"][lane]
        if lane not in ("prefix", "documents"):
            row(lane + " (tokens/s)", x["decode_tps"], y["decode_tps"])
        row(lane + " TTFT (ms)", x["ttft_ms"], y["ttft_ms"])
    for item in results["prefill"]:
        row(f"prefill {item['tokens']} (tokens/s)", item["cuda"], item["blood"])
    for mode, item in results["decode"].items():
        row(f"runner {mode} (tokens/s)", item["cuda"], item["blood"])


if __name__ == "__main__":
    main()
