#!/usr/bin/env python3
"""Compare mirrored A/B/B/A bench_server JSONL files. Refuse changed outputs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def read_run(path):
    rows = {}
    for line in path.read_text().splitlines():
        x = json.loads(line)
        k = x.get("run", 0), x["lane"], x["name"]
        if k in rows:
            raise ValueError(f"{path} has duplicate row {k}")
        rows[k] = x
    if not rows:
        raise ValueError(f"Empty benchmark file {path}")
    return rows


def compare(paths):
    runs = [read_run(p) for p in paths]
    fields = ("request_sha256", "prompt", "generated", "reasoning", "finish", "sha256")
    for p, rows in zip(paths[1:], runs[1:]):
        if rows.keys() != runs[0].keys():
            raise ValueError(f"{p} has different cases {rows.keys() ^ runs[0].keys()}")
        for key, x in rows.items():
            for field in fields:
                if runs[0][key][field] != x[field]:
                    raise ValueError(f"{p} differs at {key}, field {field}")

    def summarize(pair):
        groups = defaultdict(list)
        for i in pair:
            for (_, lane, name), x in runs[i].items():
                groups[name if lane in ("prefix", "documents") else lane].append(x)
        data = {}
        for group, batch in groups.items():
            item = dict(count=len(batch), prompt=sum(x["prompt"] for x in batch),
                        cached=sum(x["cached"] for x in batch),
                        generated=sum(x["generated"] for x in batch),
                        ttft_ms=median(x["ttft_ms"] for x in batch),
                        wall_s=sum(x["wall_s"] for x in batch))
            if batch[0]["lane"] not in ("prefix", "documents"):
                elapsed = sum(x["decode_s"] for x in batch)
                if elapsed <= 0:
                    raise ValueError(f"No timed decode in {group}")
                item["decode_tps"] = (item["generated"] - len(batch)) / elapsed
                item["wall_tps"] = item["generated"] / item["wall_s"]
            data[group] = item
        return data

    return dict(matched_cases=len(runs[0]), baseline=summarize((0, 3)), candidate=summarize((1, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=4, help="old new new old")
    print(json.dumps(compare(parser.parse_args().runs), indent=2))
