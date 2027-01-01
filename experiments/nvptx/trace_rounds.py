#!/usr/bin/env python3
"""Verify raw token IDs below the HTTP text layer in two disposable builds.

Run after the HTTP suite, with no interactive server running. Only the fixed
benchmark prompts go through these copies. Their timings are never reported.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmark import BIN, HERE, LANES, ROOT, TESTS, run


def instrument(path, experts=False):
    # Keep both models and both dispatch implementations intact. Record the
    # decisions before truncation, then each token actually delivered to the
    # text decoder (which includes hidden reasoning and terminal tokens).
    code = path.read_text()

    def before(marker, extra):
        nonlocal code
        pattern = r"(?m)^( +)" + re.escape(marker)
        matches = list(re.finditer(pattern, code))
        if len(matches) != 1:
            raise ValueError(f"Changed server entry point near {marker!r}")
        match = matches[0]
        pad = match[1]
        code = (
            code[: match.start()]
            + "".join(pad + line + "\n" for line in extra.splitlines())
            + code[match.start() :]
        )

    before("let comp_toks: i32 = 0", 'let ids_log = ""\nlet rounds_log = ""')
    before(
        "let n_commit = accepted + 1",
        """rounds_log.push("$accepted,$bonus")
for slot in 0u64..7u64 { rounds_log.push(",${drafts[slot]}") }
rounds_log.push("/")""",
    )
    for token in ("anchor", "tk", "bonus"):
        before(f"process_generated_token(tok, {token},", f'ids_log.push("${token},")')
    before(
        "let mean_acc = if rounds",
        r'std.sys.Stdio.write_out("ids $req_seq $ids_log $rounds_log\n")?',
    )
    if experts:
        from trace_experts import instrument_routes

        instrument_routes(path.parent, before)
    path.write_text(code)


def build(tmp, cuda, experts=False):
    folder = tmp / ("cuda-control" if cuda else "blood-control")
    if cuda:
        folder.mkdir()
        for file in ROOT.glob("*.blood"):
            shutil.copy2(file, folder)
        (folder / "cuda/build").mkdir(parents=True)
        shutil.copy2(ROOT / "cuda/build/libbloodling_cuda.so", folder / "cuda/build")
        command = [os.environ.get("BLOOD_SEED", "blood"), "build", "--release"]
    else:
        subprocess.run([sys.executable, HERE / "host/prepare.py", ROOT, folder, "--server"], check=True)
        command = [
            BIN.parent / "toolchain/blood",
            "build",
            "lab.main",
            "--release",
            "--gpu-arch=sm_120a",
        ]
    instrument(folder / "server.blood", experts and not cuda)
    subprocess.run([*command, "-o", "./bloodling_bin"], cwd=folder, check=True)
    return folder


def token_rows(path, baseline):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    by_request = {}
    for line in path.with_suffix(".log").read_text().splitlines():
        if not line.startswith("ids "):
            continue
        _, index, tokens, trace = line.split(" ", 3)
        if int(index) in by_request:
            raise ValueError(f"Duplicated request {index}")
        stream = [int(i) for i in tokens.rstrip(",").split(",")]
        decisions = [[int(i) for i in entry.split(",")] for entry in trace.split("/") if entry]
        # The two servers must agree even on proposals discarded at EOS.
        replay = stream[:1]
        for decision in decisions:
            accepted, bonus, *proposals = decision
            if (
                not 0 <= accepted <= 7
                or len(proposals) != 7
                or any(not 0 <= i < 200058 for i in decision[1:])
            ):
                raise ValueError(f"Invalid verification decision at request {index}")
            replay.extend(proposals[:accepted])
            replay.append(bonus)
        if replay[: len(stream)] != stream or not all(0 <= i < 200058 for i in stream):
            raise ValueError(f"Cannot replay request {index}")
        by_request[int(index)] = (stream, decisions)
    # The benchmark's first request warms the model and has no timing row.
    if len(rows) != 50 or len(baseline) != 50 or sorted(by_request) != list(range(1, 52)):
        raise ValueError("Incomplete HTTP or token trace")
    checked = []
    for i, (row, ref) in enumerate(zip(rows, baseline), 2):
        stream, decisions = by_request[i]
        if len(stream) != row["generated"] or any(
            row[k] != ref[k] for k in ref if k not in ("decode_s", "ttft_ms", "wall_s")
        ):
            raise ValueError(f"Instrumented response differs at request {i}")
        checked.append((stream, decisions))
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Parent directory of the completed http suite")
    parser.add_argument("--experts", action="store_true", help="Record and analyze final-pass expert routes")
    args = parser.parse_args()
    out = args.run.resolve()
    baseline = [json.loads(r) for r in (out / "http/0A.jsonl").read_text().splitlines()]
    report = out / "rounds"
    report.mkdir()
    for key in ("INKLING_MODEL_DIR", "INKLING_DFLASH_DIR"):
        os.environ[key] = str(Path(os.environ[key]).resolve(strict=True))
    with tempfile.TemporaryDirectory(dir=report) as tmp:
        reference = None
        for cuda, label in ((True, "cuda"), (False, "blood")):
            root = build(Path(tmp), cuda, args.experts)
            path = report / f"{label}.jsonl"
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
            traced = token_rows(path, baseline)
            if cuda:
                reference = traced
            elif reference != traced:
                mismatch = next(i for i, (a, b) in enumerate(zip(reference, traced)) if a != b)
                raise ValueError(f"Token or proposal difference at {baseline[mismatch]['name']}")
    total = sum(len(ids) for ids, _ in traced)
    steps = sum(len(rounds) for _, rounds in traced)
    payload = json.dumps(traced, separators=(",", ":")).encode()
    result = {
        "requests": len(traced),
        "generated": total,
        "rounds": steps,
        "proposals": steps * 7,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    (report / "trace.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    if args.experts:
        from trace_experts import analyze

        routes = analyze(report / "blood.log", baseline, traced)
        (report / "experts.json").write_text(json.dumps(routes, indent=2) + "\n")
        print(routes)


if __name__ == "__main__":
    main()
