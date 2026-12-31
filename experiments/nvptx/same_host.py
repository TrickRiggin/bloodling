#!/usr/bin/env python3
"""Repeat the HTTP test with one host compiler, leaving both release files alone."""

import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from benchmark import BIN, LANES, ROOT, TESTS, run
from summarize import read


def signature(rows):
    return [{k: v for k, v in r.items() if k not in ("ttft_ms", "decode_s", "wall_s")} for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Parent directory of the completed http suite")
    evidence = parser.parse_args().run.resolve()
    for key in ("INKLING_MODEL_DIR", "INKLING_DFLASH_DIR"):
        os.environ[key] = str(Path(os.environ[key]).resolve(strict=True))
    reference = signature(read(evidence / "http/0A.jsonl"))
    if len(reference) != 50:
        raise ValueError("Run the normal HTTP comparison first")

    out = evidence / "host"
    out.mkdir()
    control = out / "cuda"
    (control / "cuda/build").mkdir(parents=True)
    for p in ROOT.glob("*.blood"):
        shutil.copy2(p, control)
    shutil.copy2(ROOT / "cuda/build/libbloodling_cuda.so", control / "cuda/build")
    subprocess.run(
        [
            BIN.parent / "toolchain/blood",
            "build",
            "--release",
            "--gpu-arch=sm_120a",
            "-o",
            "./bloodling_bin",
        ],
        check=True,
        cwd=control,
    )
    hashes = [hashlib.sha256((d / "bloodling_bin").read_bytes()).hexdigest() for d in (ROOT, control)]
    print(hashes[0], "release host")
    print(hashes[1], "experimental host, release CUDA")
    times = {"A": [], "B": []}
    paths = []
    for i, key in enumerate("ABBA"):
        path = out / f"{i}{key}.jsonl"
        paths.append(path)
        run(
            [
                sys.executable,
                TESTS / "bench_server.py",
                "--root",
                control if key == "A" else BIN,
                "--ctx",
                "65536",
                "--tokens",
                "512",
                "--lanes",
                LANES,
            ],
            path,
        )
        rows = read(path)
        if signature(rows) != reference:
            raise ValueError(f"Response or count changed in {path}")
        times[key].append(sum(r["wall_s"] for r in rows))
        print(i, key, times[key][-1], flush=True)
    run([sys.executable, TESTS / "compare_runs.py", *paths], out / "abba.json")
    result = {
        "release_sha256": hashes[0],
        "host_cuda_sha256": hashes[1],
        "seconds": times,
        "cuda": statistics.mean(times["A"]),
        "blood": statistics.mean(times["B"]),
    }
    (out / "control.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
