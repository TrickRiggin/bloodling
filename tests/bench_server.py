#!/usr/bin/env python3
"""Single-client, reproducible HTTP benchmarks. Uses only the Python standard library."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request


PROMPTS = [
    ("chat-trench", "Write a clear, detailed 400-word explanation of how underground utility locating works before trenching, including potholing, tolerance zones, and why hand digging is required near marked lines."),
    ("chat-cooling", "Write a clear, detailed 400-word explanation of why a desktop GPU running local LLM inference gets hotter during long prompt prefill than during single-user token generation."),
    ("code-parser", "Write a complete, well-structured Python module (no external dependencies) that parses a streaming Server-Sent Events (SSE) HTTP byte stream, handles multi-line data fields, comments, retry values, and incomplete UTF-8 chunk boundaries, and includes unit tests using unittest."),
    ("code-ring", "Write a complete Python CLI script that reads Linux /sys/class/infiniband port states and rates across multiple hosts in parallel using ThreadPoolExecutor, compares against an expected ring topology JSON, and outputs a summary table and JSON report with exit code 1 on any degraded link."),
]


@contextlib.contextmanager
def serve(root, ctx, extra=(), log=None, env=None, dtype="fp8"):
    """Boot a dedicated loopback process. Close only the server we launched."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    target = os.getenv("INKLING_MODEL_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini"))
    draft = os.getenv("INKLING_DFLASH_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini-DFlash2"))
    env = (os.environ if env is None else env).copy()
    env["LD_LIBRARY_PATH"] = str(root / "cuda/build") + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [str(root / "bloodling_bin"), "serve", target, draft, str(port),
           dtype, "127.0.0.1", str(ctx), *extra]
    with subprocess.Popen(cmd, cwd=root, env=env, stdout=log or sys.stderr,
                          stderr=subprocess.STDOUT) as proc:
        try:
            start = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited during startup with {proc.returncode}")
                if time.monotonic() - start > 180:
                    raise TimeoutError("Server startup took over three minutes")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as r:
                        health = json.load(r)
                except urllib.error.URLError:
                    time.sleep(0.1)
                    continue
                assert health["status"] == "ok" and health["max_ctx"] == ctx, health
                break
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def complete(url, **params):
    data = json.dumps(dict(model="Inkling-2-Mini", stream=True,
                           stream_options={"include_usage": True}, **params)).encode()
    req = urllib.request.Request(url + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    parts = {"content": [], "reasoning_content": []}
    first = last = finish = usage = None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            chunk = line[5:].strip()
            if chunk == b"[DONE]":
                break
            obj = json.loads(chunk)
            if "error" in obj:
                raise RuntimeError(obj["error"])
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices", []):
                finish = choice.get("finish_reason") or finish
                for key, buf in parts.items():
                    delta = choice.get("delta", {}).get(key)
                    if delta:
                        last = time.perf_counter()
                        first = first or last
                        buf.append(delta)
        else:
            raise RuntimeError("Stream ended without [DONE]")
    end = time.perf_counter()
    assert finish in ("length", "stop") and usage and first and last, (finish, usage)
    text = {k: "".join(v) for k, v in parts.items()}
    total = usage["completion_tokens"]
    assert total <= params["max_tokens"]
    if finish == "length":
        assert total == params["max_tokens"]
    return dict(request_sha256=hashlib.sha256(data).hexdigest(),
                prompt=usage["prompt_tokens"], cached=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                generated=total, reasoning=usage["completion_tokens_details"]["reasoning_tokens"],
                finish=finish, ttft_ms=1000*(first-start), decode_s=last-first, wall_s=end-start,
                sha256=hashlib.sha256(json.dumps(text, sort_keys=True).encode()).hexdigest()), text


def cases(tokens):
    for lane, temp, p, effort in [("greedy", 0., 1., None),
                                  ("sampled", .7, .95, None),
                                  ("direct", 0., 1., "none")]:
        for name, prompt in PROMPTS:
            args = dict(messages=[dict(role="user", content=prompt)], max_tokens=tokens,
                        seed=1234, temperature=temp, top_p=p)
            if effort is not None:
                args["reasoning_effort"] = effort
            yield lane, name, args
    for label, count in [("short", 26), ("medium", 213), ("long", 820)]:
        doc = ("The pickup reference for this job is ALDER-8841.\n" +
               "".join(f"Field note {i}: the crew checked the orange conduit and recorded the elevation.\n"
                       for i in range(count)))
        user = [dict(role="user", content=doc + "Repeat only the pickup reference.")]
        for scenario in ["cold", "repeat", "append", "edit"]:
            if scenario == "append":
                messages = user + [dict(role="assistant", content="ALDER-8841"),
                                   dict(role="user", content="What was the reference? Reply with just the code.")]
            elif scenario == "edit":
                messages = [dict(role="user", content=doc + "Print the pickup reference only.")]
            else:
                messages = user
            yield "prefix", label+"-"+scenario, dict(messages=messages, max_tokens=24,
                                                       prompt_cache_key=label,
                                                       temperature=0., reasoning_effort="none")

    # Optional long-context generation and system-prompt reuse suites.
    # Keep these separate from the original four-prompt launch workload.
    for size in (8192, 32768):
        text = ("The following is a field log. " + " clear" * size +
                "\nDraft a detailed 500-word project handoff explaining how to audit this log "
                "and document missing evidence, including a checklist and a worked example.")
        yield f"context-{size}", "handoff", dict(messages=[dict(role="user", content=text)],
                                                temperature=0., reasoning_effort="none", max_tokens=tokens,
                                                prompt_cache_key=f"context-{size}")
    for size in (3465, 13655):
        system = ("You are a concise field report assistant. Here are job notes:\n" + " field" * size +
                  "\nThe ticket is ALDER-8841. Follow the final instruction.")
        for name, n, color in [("one", 876, "blue"), ("two", 975, "green"),
                               ("three", 1583, "tan"), ("four", 156, "white"),
                               ("again", 970, "red"), ("repeat", 970, "red")]:
            text = "User log:" + (" " + color) * n + "\nRepeat only the ticket."
            yield "documents", f"doc-{size}-{name}", dict(
                messages=[dict(role="system", content=system), dict(role="user", content=text)],
                temperature=0., reasoning_effort="none", prompt_cache_key=str(size), max_tokens=24)


    # Cases kept separate from the four launch prompts when tuning verification widths.
    for name, txt, direct in [
        ('email', 'Write a two-paragraph email to a customer explaining a weather delay to Thursday, including a checking-in date, without making up facts. Keep it under 160 words.', True),
        ('math', 'A crew installs 215 feet per shift. It has 11,680 feet left and adds a second crew at 60% productivity after 5 shifts. What is the earliest they could finish if shifts are 10 hours? Explain.', False),
        ('story', 'Write a scene in a novel about a lighthouse keeper who discovers the waves have stopped. Make the setting sound like Puget Sound in winter. Use at least 550 words.', True),
        ('python', 'Implement a CSV reader and report writer in Python for a field production log, with date, cost code, hours, and footage. Summarize daily and monthly totals, handle quoted CSV, and include examples.', False),
        ('copy', 'Transcribe every numbered record below verbatim. Use no markup or additional commentary.\n'+''.join(f'Ticket {i:03}: pole {i*17} cleared; span is {i*2+48} ft.\n' for i in range(40)), True),
        ('sql', 'Create a DuckDB SQL query with daily job cost, previous 30-day moving average, 10-day median, and highest-cost crew for each pay period. Show an example of a validation query.', True),
        ('list', 'List the integers 1 to 220, one per line, each followed by a space and its square. No introduction.', True),
        ('explain', 'A nontechnical supervisor is trying to understand a bid estimate. Explain how field productivity, mobilization, permits, crew mix, and traffic control change the cost per foot. Give worked examples.', False),
        ('longedit', 'The following is a series of daily field reports. Summarize what changed and write an actionable plan to complete the job on schedule.\n'+''.join(f'Day {i}. The crew set {5+i%4} poles. Remaining work is {2460-6*i} poles. Delay was {i%3} hours.\n' for i in range(160)), True),
        ('multilingual', 'En español, describe cómo se planifica un proyecto de renovación de una biblioteca pública. Incluye ejemplos para cada fase y explica los riesgos a los vecinos.', True),
        ('json', 'Return a JSON array with 40 construction material entries. Use monotonically increasing "id" starting at 100, then "name", "unit" and "quantity". No markdown.', False),
        ('design', 'Propose a reservation system for a community orchestra practice space. Address payments, conflicts, changing membership and weekly recurring reservations. Include actual rules and one difficult scenario.', True),
    ]:
        args = dict(messages=[dict(role="user", content=txt)], seed=1234, max_tokens=tokens,
                    temperature=0., prompt_cache_key=name)
        if direct:
            args["reasoning_effort"] = "none"
        yield "mixed", name, args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--ctx", type=int, default=65536)
    parser.add_argument("--lanes", default="greedy,sampled,direct,prefix",
                        help="comma-separated list, optionally add documents,context-8192,context-32768,mixed")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--cache", choices=("cache", "no-cache"), help="omit for an older reference build")
    parser.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    args = parser.parse_args()
    lanes = set(args.lanes.split(","))
    unknown = lanes - {lane for lane, _, _ in cases(args.tokens)}
    if unknown:
        parser.error(f"unknown benchmark lanes {sorted(unknown)}")
    with serve(args.root.resolve(), args.ctx, [args.cache] if args.cache else [], dtype=args.dtype) as url:
        complete(url, messages=[dict(role="user", content="Write a detailed history of bridge design.")],
                 temperature=0., max_tokens=512, reasoning_effort="none")
        for run in range(args.runs):
            for lane, name, params in cases(args.tokens):
                if lane not in lanes:
                    continue
                row, text = complete(url, **params)
                if lane.startswith("context-") or lane == "mixed":
                    assert row["cached"] == 0, row
                if lane in ("prefix", "documents"):
                    if name.endswith(("-cold", "-one")):
                        assert row["cached"] == 0, row
                    assert "ALDER-8841" in text["content"], (name, text["content"])
                print(json.dumps(dict(run=run, lane=lane, name=name, **row)), flush=True)
        # The single-client server writes diagnostics after sending [DONE].
        # Let it finish the final request before terminating it, or a large
        # verification trace can be truncated. This exchange is untimed.
        with urllib.request.urlopen(url + "/health", timeout=180) as response:
            health = json.load(response)
        if health["status"] != "ok" or health["max_ctx"] != args.ctx:
            raise RuntimeError(f"Unexpected health after the final request: {health}")


if __name__ == "__main__":
    main()
