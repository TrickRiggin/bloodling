#!/usr/bin/env python3
"""Compare a warm HTTP session against cold responses, including edits and ring wraps."""
import argparse
import json
from pathlib import Path
import urllib.error
import urllib.request

from bench_server import complete, serve

ROOT = Path(__file__).resolve().parents[1]


def job(text, *, seed=4321, temperature=0.7, key="alpha", length=48):
    return dict(messages=[dict(role="user", content=text)], prompt_cache_key=key,
                max_tokens=length, reasoning_effort="none", seed=seed,
                temperature=temperature, top_p=0.95)


def filler(n):
    # The repeated word uses exactly one token. Set n using a measured template.
    return "Log:" + " red" * n + "\nWrite a detailed history of bridge construction."


def cases(overhead, long):
    task = "Discuss the pros and cons of steel and concrete in bridge design."
    yield "short", job(task), "miss"
    yield "repeat", job(task), "exact"
    yield "new-seed", job(task, seed=2345), "exact"
    yield "greedy", job(task, temperature=0), "exact"
    yield "other-key", job(task, key="beta"), "miss"
    yield "switch-back", job(task), "miss"
    doc = "A record of field inspections.\n" + "".join(
        f"Row {i} logged a clean vault and a locked lid on arrival.\n" for i in range(175))
    suffix = "\nWhat is the LAST ticket code? Give only that code."
    for name, code, hit in [("base", "ZINC-9245", "miss"), ("sibling", "PEAR-1056", "partial"),
                            ("shorter", "ZINC-9245", "partial")]:
        text = doc + "Final ticket " + code + suffix
        yield name, job(text, temperature=0), hit
        if name == "base":
            follow = job(text)
            follow["messages"].extend([dict(role="assistant", content=code),
                                       dict(role="user", content="Spell that out in words.")])
            yield "follow", follow, "partial"
    yield "early-edit", job("Correction to the log. " + doc + suffix), "miss"
    yield "deep-edit", job(doc + suffix), "miss"
    yield "evicted", job(doc[:len(doc)//2] + suffix), "miss"
    # Exercise every field used for reusing the rendered messages. The
    # first full user message can be shared while the later fields change.
    def turns(role="assistant", name="crew", reason="review the daily log", effort="none"):
        params = job(task, key="history", length=32)
        params["messages"] = [
            dict(role="user", content="Field reports:" + " clear" * 182),
            dict(role=role, content="The crew set twelve poles.", name=name, reasoning_content=reason),
            dict(role="user", content="Explain how you would check the day's progress."),
        ]
        params["reasoning_effort"] = effort
        return params

    yield "history", turns(), "miss"
    yield "reasoning-update", turns(reason="count the new poles"), "partial"
    yield "named-assistant", turns(name="foreman", reason="count the new poles"), "partial"
    yield "role-update", turns(role="tool", name="foreman", reason=""), "partial"
    yield "template-update", turns(role="tool", name="foreman", reason="", effort="high"), "miss"
    yield "template-repeat", turns(role="tool", name="foreman", reason="", effort="high"), "exact"
    # Exact 64/512/1024 boundaries, tiny tails, attention wrap and an edit
    # that shortens the prompt beyond the oldest live checkpoint.
    for i, n in enumerate([63, 64, 65, 72, 73, 127, 128, 129, 511, 512, 513, 520,
                           521, 575, 576, 580, 1023, 1024, 1025, 1032, 1033,
                           1536, 2047, 2048, 2049, 2561, 3072, 2874, 2680, 2200]):
        hit = "miss" if i < 6 or n == 2200 else "partial"
        yield f"n{n}", job(filler(n-overhead), key="boundaries"), hit
    yield "wrap-same", job(filler(2200-overhead), key="boundaries", seed=123), "exact"
    # Move the last message boundary beyond the 512-token tail. Reuse
    # the instructions even when the entire final document is replaced.
    def with_system(word, n, *, start="Route A.", key="system", code="MOSS-2468"):
        system = (start + " field" * 3109 +
                  "\nThe pickup code is " + code + ". Always use this exact code.")
        request = job("Daily log:" + (" " + word) * n +
                      "\nRespond with only the pickup code.", key=key, temperature=0.)
        request["messages"].insert(0, dict(role="system", content=system))
        return request

    yield "instructions", with_system("blue", 1109), "miss"
    yield "new-doc", with_system("green", 1356), "partial"
    yield "short-doc", with_system("red", 97), "partial"
    yield "after-short", with_system("red", 109), "partial"
    yield "another-doc", with_system("white", 2108), "partial"
    yield "system-repeat", with_system("white", 2108), "exact"
    yield "system-key", with_system("orange", 1097, key="other"), "miss"
    yield "system-reset", with_system("blue", 1109), "miss"
    yield "system-change", with_system("green", 1230, start="Route B.", code="SAGE-7531"), "miss"
    yield "new-system", with_system("blue", 257, start="Route B.", code="SAGE-7531"), "partial"
    if long:
        # Force generation past the 2048-slot circular cache. Rewind on the
        # next request and then change a few tokens at the end of a long prompt.
        deep = job("Write a very long Python implementation of an SQL query parser, "
                   "compiler, optimizer and runtime with a large test suite.", length=2304)
        yield "long-decode", deep, "miss"
        yield "after-long-decode", {**deep, "max_tokens": 128}, "exact"
        for n in [8193, 8197, 16383, 16384, 16389, 64991, 64992, 65001]:
            yield f"n{n}", job(filler(n-overhead), key="long"), (
                "miss" if n == 8193 else "partial")


def run(url, name, args, expected):
    row, text = complete(url, **args)
    n, cached = row["prompt"], row["cached"]
    if name[0] == "n" and name[1:].isdigit():
        assert n == int(name[1:]), (name, row)
    if expected == "miss":
        assert cached == 0, (name, row)
    elif expected == "exact":
        assert cached == n, (name, row)
    else:
        assert 0 < cached < n and cached % 64 == 0, (name, row)
    if name in ("base", "shorter"):
        assert "ZINC-9245" in text["content"], (name, text)
    if name == "sibling":
        assert "PEAR-1056" in text["content"], (name, text)
    if name in ("instructions", "new-doc", "system-repeat"):
        assert "MOSS-2468" in text["content"], (name, text)
    if name in ("system-change", "new-system"):
        assert "SAGE-7531" in text["content"], (name, text)
    if name == "long-decode":
        assert row["generated"] > 2048, "generation ended before ring wrap"
    print(f"{name:20} {cached:6}/{n} cached, {row['ttft_ms']:8.2f} ms, "
          f"{row['generated']:4} tokens, {row['sha256'][:16]}", flush=True)
    return tuple(row[k] for k in ("prompt", "finish", "generated", "reasoning", "sha256"))


def check_nonstream(url):
    def post(params):
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(params).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=90) as res:
            return json.load(res)

    params = job("What is a culvert?", key="non-stream")
    cold = post(params)
    try:
        post({**params, "messages": []})
    except urllib.error.HTTPError as exc:
        assert exc.code == 400, exc.code
    else:
        raise AssertionError("empty messages accepted")
    same = post(params)
    assert cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
    assert same["usage"]["prompt_tokens_details"]["cached_tokens"] == same["usage"]["prompt_tokens"]
    assert cold["choices"] == same["choices"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=ROOT)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    args = parser.parse_args()
    ctx = 65536 if args.long else 8192
    with serve(args.reference_root.resolve(), ctx, ["no-cache"], dtype=args.dtype) as url:
        overhead = complete(url, **job(filler(10), length=8))[0]["prompt"] - 10
        jobs = list(cases(overhead, args.long))
        cold = {name: run(url, name, params, "miss") for name, params, _ in jobs}
        assert cold["repeat"] != cold["new-seed"], "seed did not change this fixture"
    with serve(ROOT, ctx, ["cache"], dtype=args.dtype) as url:
        for name, params, hit in jobs:
            got = run(url, name, params, hit)
            assert cold[name] == got, (name, cold[name], got)
        check_nonstream(url)
    print(f"PASS: {len(jobs)} cold/warm pairs, non-stream repeat and invalid request")


if __name__ == "__main__":
    main()
