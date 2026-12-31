"""Matched target or speculative decoding latency. Each fresh process loads the same weights.
A timed sample is a full response. Omit the initial unmeasured pass.
Score dumps are separate and never used for timing.
"""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
from pathlib import Path

PROMPTS = [
    "Name the capital of France. Answer with the city name only.",
    "Write a Python function to merge overlapping intervals. Give two test cases.",
    "A crew installs 275 feet of pipe on Monday. On Tuesday it installs 20 percent more, and on Wednesday half of Monday's length. How much did it install? Check your arithmetic.",
    "Translate to Japanese and French. Preserve the emoji and the number. The café opens at 07:30. ☕",
    "Return only JSON with keys day, amount and unit for each line.\n"
    + "\n".join(f"Day {d} installed {d * 17 + 5} feet of conduit." for d in range(1, 49)),
]


def read_run(output, rounds, prompts):
    rows = []
    for line in output.splitlines():
        if not line.startswith("step "):
            continue
        _, r, i, n, length, first, elapsed, raw = line.split()
        ids = [int(x) for x in raw.rstrip(",").split(",")]
        if len(ids) != int(length) or not ids or not all(0 <= t < 200058 for t in ids):
            raise ValueError(line)
        rows.append(
            {
                "rep": int(r),
                "case": int(i),
                "prompt": int(n),
                "generated": len(ids),
                "first_ns": int(first),
                "decode_ns": int(elapsed),
                "ids_hash": hashlib.sha256(raw.encode()).hexdigest(),
            }
        )
    expected = [(r, i) for r in range(rounds) for i in range(len(prompts))]
    if [(x["rep"], x["case"]) for x in rows] != expected:
        raise ValueError("Unexpected ordering or missing requests")
    return rows


def run(exe, model, tokens, rounds, prompts, audit_dir=None, draft=None, mode="adaptive"):
    args = [exe, model, str(tokens), str(rounds), audit_dir or "-"]
    if draft:
        args.extend([draft, mode])
    args.extend(prompts)
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    if not exe.name.startswith("ref_"):
        env.pop("LD_LIBRARY_PATH", None)
    proc = subprocess.run(args, check=True, env=env, stdout=subprocess.PIPE)
    output = proc.stdout.decode()
    rows = read_run(output, rounds, prompts)
    if draft:
        stats = [line.split()[1:] for line in output.splitlines() if line.startswith("rounds ")]
        if len(stats) != len(rows):
            raise ValueError("Missing draft statistics")
        traces = {}
        for line in output.splitlines():
            if line.startswith("verify "):
                _, r, i, data = line.split()
                guesses = [int(x) for x in data.rstrip(",").split(",")]
                if not 8 <= len(guesses) <= 15 or any(not 0 <= x < 200058 for x in guesses):
                    raise ValueError("Invalid draft results")
                traces.setdefault((int(r), int(i)), []).append(data)
        saved = [line.split()[1:] for line in output.splitlines() if line.startswith("cache ")]
        if mode == "cache" or saved:
            if len(saved) != len(rows):
                raise ValueError("Missing prefix usage")
            for row, (rr, ii, count, pinned) in zip(rows, saved):
                if (int(rr), int(ii)) != (row["rep"], row["case"]):
                    raise ValueError("Prefix case mismatch")
                row.update(reused=int(count), pinned=pinned == "true")
        for row, stat in zip(rows, stats):
            r, i, steps, accepted, checked = map(int, stat)
            if (r, i) != (row["rep"], row["case"]):
                raise ValueError("Draft case mismatch")
            row.update(steps=steps, accepted=accepted, verified=checked)
            if audit_dir:
                raw = traces.get((r, i), [])
                if len(raw) != steps:
                    raise ValueError("Missing verification trace")
                row["round_hash"] = hashlib.sha256("\\n".join(raw).encode()).hexdigest()
    return output, rows


def report(rows):
    generated = sum(x["generated"] - 1 for x in rows)
    return "{:.2f} t/s, {:.3f} ms/step, {:.2f} ms TTFT (case 0)".format(
        generated * 1e9 / sum(x["decode_ns"] for x in rows),
        sum(x["decode_ns"] for x in rows) / 1e6 / generated,
        statistics.median(x["first_ns"] for x in rows if x["case"] == 0) / 1e6,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("binaries", nargs="+", type=Path)
    p.add_argument("--tokens", type=int, default=256)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--draft", type=Path)
    p.add_argument("--mode", choices=("target", "adaptive", "fixed", "cache"), default="adaptive")
    p.add_argument("--long", action="store_true")
    p.add_argument("--reuse", action="store_true")
    args = p.parse_args()
    if not args.draft and (args.mode != "adaptive" or args.reuse):
        p.error("specify --draft")
    if args.reuse and args.mode != "cache":
        p.error("--reuse requires --mode cache")
    if args.tokens < 2 or args.rounds < 1:
        p.error("need at least two tokens and one measured round")
    args.log.mkdir(parents=True, exist_ok=False)
    prompts = PROMPTS[:4] if args.quick else PROMPTS
    if args.long:
        prompts = [
            (
                "The following is a field log. "
                + " clear" * size
                + "\\nDraft a detailed 500-word project handoff explaining how to audit this log "
                "and document missing evidence, including a checklist and a worked example."
            )
            for size in (2048, 8192)
        ]
    if args.reuse:
        header = "Check the following daily field log." + " done" * 1060
        long = header + " clear" * 1350
        todo = "\nList five things the foreman should double-check before approving this log."
        prompts = [
            long + todo,
            long + todo,
            long + " pending" * 51 + todo,
            header + " missing" * 1031 + todo,
            header + " missing" * 1031 + todo,
            "Explain why water expands on freezing in one paragraph.",
        ]
    reference = None
    refdir = None
    times = 1 if args.audit else args.rounds + 1
    for ix, exe in enumerate(args.binaries):
        name = f"{ix:02d}-{exe.name}"
        artifacts = None
        if args.audit:
            artifacts = args.log / name
            artifacts.mkdir()
        output, rows = run(
            exe.resolve(), args.model, args.tokens, times, prompts, artifacts, args.draft, args.mode
        )
        (args.log / f"{name}.out").write_text(output)
        (args.log / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        sig = [
            (
                x["case"],
                x["prompt"],
                x["generated"],
                x["ids_hash"],
                x.get("round_hash"),
                x.get("steps"),
                x.get("verified"),
                x.get("accepted"),
                x.get("reused"),
                x.get("pinned"),
            )
            for x in rows
        ]
        if reference is None:
            reference = sig[: len(prompts)]
        if sig != reference * times:
            raise ValueError(f"Output mismatch {name}")
        if args.audit and args.draft:
            print(name, sum(x["steps"] for x in rows), "draft rounds", flush=True)
        elif args.audit:
            expected = sum(x["prompt"] + x["generated"] - 1 for x in rows)
            files = list(artifacts.glob("*.f32"))
            if len(files) != expected:
                raise ValueError("Incomplete score dump")
            dig = hashlib.sha256()
            for f in sorted(files):
                data = f.read_bytes()
                if len(data) != 200058 * 4:
                    raise ValueError(f"Wrong shape {f}")
                dig.update(data)
                if refdir is not None and (refdir / f.name).read_bytes() != data:
                    raise ValueError(f"Mismatched vocabulary scores {f}")
            if not ix:
                refdir = artifacts
            print(
                name,
                len(files),
                "positions",
                f"{len(files) * 200058:,}",
                "scores",
                dig.hexdigest(),
                flush=True,
            )
        else:
            print(name, report([x for x in rows if x["rep"]]), flush=True)


if __name__ == "__main__":
    main()
