#!/usr/bin/env python3
"""Run matched, single-client benchmarks and output checks. No network beyond loopback."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TESTS = ROOT / "tests"
BIN = Path(os.environ.get("BLOOD_GPU_BUILD", Path.home() / ".cache/bloodling/nvptx")).resolve() / "bin"
LANES = "greedy,sampled,direct,prefix,documents,context-8192,context-32768,mixed"
ORDER = "ABBABAAB"  # fresh processes, first CUDA then Blood in the two mirrored blocks
LENGTHS = [9, 25, 64, 128, 256, 512, 1024, 2048, 8192, 32768, 65536]
AUDIT = [
    1,
    2,
    7,
    8,
    9,
    16,
    25,
    32,
    39,
    48,
    54,
    64,
    65,
    96,
    127,
    128,
    224,
    255,
    256,
    257,
    320,
    448,
    451,
    511,
    512,
    513,
    520,
    521,
    768,
    1020,
    1023,
    1024,
    1025,
    1028,
    1032,
    1033,
    1500,
    2048,
    4096,
    8192,
    32768,
    65536,
]


def environment(cuda=False):
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.pop("PYTHONOPTIMIZE", None)
    env.pop("LD_LIBRARY_PATH", None)
    if cuda:
        env["LD_LIBRARY_PATH"] = str(ROOT / "cuda/build")
    return env


def run(cmd, output, *, cuda=False):
    log = output.with_suffix(".log")
    print(output.name, flush=True)
    with output.open("w") as stream, log.open("w") as errors:
        result = subprocess.run(cmd, check=False, stdout=stream, stderr=errors, env=environment(cuda))
    if result.returncode:
        sys.stderr.write(log.read_text()[-4000:])
        result.check_returncode()


def serve(output):
    # bench_server sets the release library path for its own --root. The
    # candidate runs from a different directory containing no cuda/build.
    paths = []
    reference = None
    for i, label in enumerate(ORDER):
        path = output / f"{i}{label}.jsonl"
        paths.append(path)
        root = ROOT if label == "A" else BIN
        run(
            [
                sys.executable,
                TESTS / "bench_server.py",
                "--root",
                root,
                "--ctx",
                "65536",
                "--tokens",
                "512",
                "--lanes",
                LANES,
            ],
            path,
        )
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        signatures = [
            {k: v for k, v in row.items() if k not in ("wall_s", "decode_s", "ttft_ms")} for row in rows
        ]
        if reference is None:
            reference = signatures
        if len(rows) != 50 or signatures != reference:
            raise ValueError(f"Missing, reordered or changed HTTP response or cache count in {path}")
        print(f"{sum(row['wall_s'] for row in rows):.4f} s", flush=True)
    for k, idx in [("ABBA", (0, 1, 2, 3)), ("BAAB", (5, 4, 7, 6))]:
        run([sys.executable, TESTS / "compare_runs.py", *(paths[i] for i in idx)], output / f"{k}.json")
    print("All HTTP outputs and cache counts match.")


def cache(output):
    # Give the stock test its own candidate root, without editing the checkout.
    tests = output / "warm/tests"
    tests.mkdir(parents=True)
    for name in ("bench_server.py", "test_prefix_cache.py"):
        shutil.copy2(TESTS / name, tests / name)
    (tests.parent / "bloodling_bin").symlink_to(BIN / "bloodling_bin")
    run(
        [sys.executable, tests / "test_prefix_cache.py", "--long", "--reference-root", ROOT],
        output / "prefix.txt",
    )
    print((output / "prefix.txt").read_text().splitlines()[-1])


def prefill(output, target, draft, audit):
    lengths = AUDIT if audit else LENGTHS
    rounds = 1 if audit else 3
    order = "AB" if audit else ORDER
    ref = None
    times = {"A": {}, "B": {}}
    for i, label in enumerate(order):
        exe = "ref_prefill" if label == "A" else "blood_prefill"
        stem = f"{i}-{exe}"
        dump = output / stem
        if audit:
            dump.mkdir()
        path = output / f"{stem}.out"
        run(
            [BIN / exe, target, draft, str(rounds), dump if audit else "-", *map(str, lengths)],
            path,
            cuda=label == "A",
        )
        seen = {}
        for line in path.read_text().splitlines():
            if not line.startswith("prefill "):
                continue
            r, n, ns, token = map(int, line.split()[1:])
            if (r, n) in seen or ns <= 0:
                raise ValueError(line)
            seen[r, n] = token
            if r:
                times[label].setdefault(n, []).append(ns)
        if ref is None:
            ref = {n: seen[0, n] for n in lengths}
        if seen != {(r, n): ref[n] for r in range(rounds) for n in lengths}:
            raise ValueError(f"Missing prefill row or token mismatch in {path}")
        if audit:
            digest = hashlib.sha256()
            for n in lengths:
                f = f"0-{n}.f32"
                scores = (dump / f).read_bytes()
                if len(scores) != 200058 * 4 or (
                    i and scores != (output / "0-ref_prefill" / f).read_bytes()
                ):
                    raise ValueError(f"Prefill score mismatch at {n} tokens")
                digest.update(scores)
            print(f"{len(lengths) * 200058:,} scores, SHA256 {digest.hexdigest()}", flush=True)
    if audit:
        # Exercise the independent FP32 gate and its planted fault on the full
        # vocabulary at maximum context, separate from throughput measurements.
        run(
            [
                sys.executable,
                TESTS / "kernel_gate.py",
                "compare",
                "--dtype",
                "f32",
                "--bit-exact",
                "--ref-bin",
                output / "0-ref_prefill/0-65536.f32",
                "--cand-bin",
                output / "1-blood_prefill/0-65536.f32",
                "--json",
                output / "control.json",
            ],
            output / "control.txt",
        )
    else:
        print("prompt_tokens,cuda_tokens_per_s,blood_tokens_per_s")
        for n in lengths:
            a, b = (n * 1e9 / statistics.median(times[k][n]) for k in "AB")
            print(f"{n},{a:.2f},{b:.2f}")


def decode(output, target, draft, audit):
    expected = None
    for mode in ("greedy", "target", "fixed", "adaptive", "cache"):
        suite = "greedy" if mode == "greedy" else "spec"
        runners = [
            BIN / (f"ref_{suite}" if k == "A" else f"blood_{suite}")
            for k in ("AB" if audit else "ABBA")
        ]
        flags = [] if mode == "greedy" else ["--draft", draft, "--mode", mode]
        if mode == "cache":
            flags.append("--reuse")
        if audit:
            flags.append("--audit")
        run(
            [
                sys.executable,
                HERE / "host/trial.py",
                target,
                output / mode,
                *runners,
                "--tokens",
                "256",
                "--rounds",
                "3",
                *flags,
            ],
            output / f"{mode}.txt",
            cuda=True,
        )
        print((output / f"{mode}.txt").read_text(), end="", flush=True)
        # Only compare drafting against the target after identical prefill.
        # The separate greedy audit intentionally ingests one token at a time.
        if mode in ("target", "fixed", "adaptive"):
            path = output / mode / "00-ref_spec.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            signature = [(x["case"], x["prompt"], x["generated"], x["ids_hash"]) for x in rows]
            if mode == "target":
                expected = signature
            elif signature != expected:
                raise ValueError(f"Drafting changed the target-only response in {mode}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["http", "cache", "audit", "prefill", "decode"])
    parser.add_argument("output", type=Path, help="A fresh evidence directory")
    args = parser.parse_args()
    target = Path(os.environ["INKLING_MODEL_DIR"]).resolve(strict=True)
    draft = Path(os.environ["INKLING_DFLASH_DIR"]).resolve(strict=True)
    os.environ.update(INKLING_MODEL_DIR=str(target), INKLING_DFLASH_DIR=str(draft))
    out = args.output.resolve()
    out.mkdir(parents=True)
    if args.suite == "http":
        serve(out)
    if args.suite == "cache":
        cache(out)
    if args.suite in ("prefill", "audit"):
        prefill(out, target, draft, args.suite == "audit")
    if args.suite in ("decode", "audit"):
        decode(out, target, draft, args.suite == "audit")


if __name__ == "__main__":
    main()
