#!/usr/bin/env python3
"""
End-to-end verification suite for Bloodling's native Blood 0.0.26 OpenAI endpoint:
  1. o200k BPE tokenizer parity vs HuggingFace AutoTokenizer (torture suite + Inkling chat templates)
  2. GPU `bl_spec_sample_block` exactness (greedy + unbiased Leviathan/Chen top-p distribution)
  3. Live `bloodling serve` HTTP/1.1 + SSE tests: /health, /v1/models, non-stream, SSE stream,
     thinking/reasoning_content split, stop sequences, multi-turn, and sampled_512 / greedy_512 tok/s!
"""
import ctypes
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
import numpy as np

from bench_server import PROMPTS

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "bloodling_bin"
MODEL_DIR = os.environ.get("INKLING_MODEL_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini"))
DFLASH_DIR = os.environ.get("INKLING_DFLASH_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini-DFlash2"))
PORT = int(os.environ.get("BLOODLING_TEST_PORT", "18091"))
BASE_URL = f"http://127.0.0.1:{PORT}"


def test_gpu_sampler():
    print("== 1. Testing GPU bl_spec_sample_block (greedy + exact top-p target distribution) ==")
    sys.path.insert(0, str(ROOT / "tests"))
    import test_kernels as tk
    lib = tk.load_lib()
    assert lib.bl_init(0) == 0
    lib.bl_spec_sample_block.argtypes = [
        ctypes.c_uint64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint64, ctypes.c_float, ctypes.c_float,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.bl_spec_sample_block.restype = ctypes.c_int32
    lib.bl_sample_round.argtypes = lib.bl_spec_sample_block.argtypes + [ctypes.c_uint64]
    lib.bl_sample_round.restype = ctypes.c_int32

    rng = np.random.default_rng(20261230)
    V = 2048
    logits = rng.normal(0.0, 2.0, size=(8, V)).astype(np.float32)
    argmaxes = np.argmax(logits, axis=-1).astype(np.int64)

    # 1a. Greedy exact acceptance: match first 4 drafts, mismatch 5th -> accepted=4, bonus=argmaxes[4]
    drafts = argmaxes[:7].copy()
    drafts[4] = (drafts[4] + 1) % V
    d_log = tk.GpuBuf.from_array(lib, logits)
    d_dr = tk.GpuBuf.from_array(lib, drafts)
    d_acc = tk.GpuBuf(lib, 4)
    d_bon = tk.GpuBuf(lib, 8)
    assert lib.bl_spec_sample_block(d_log.ptr, 8, V, d_dr.ptr, 0.0, 1.0, 1, d_acc.ptr, d_bon.ptr) == 0
    acc = int(d_acc.download_i32((1,))[0])
    bon = int(d_bon.download_i64((1,))[0])
    assert acc == 4 and bon == int(argmaxes[4]), f"greedy mismatch: acc={acc}, bon={bon}, want 4 & {argmaxes[4]}"

    # 1b. Greedy all-7 accepted -> accepted=7, bonus=argmaxes[7]
    d_dr_all = tk.GpuBuf.from_array(lib, argmaxes[:7].copy())
    assert lib.bl_spec_sample_block(d_log.ptr, 8, V, d_dr_all.ptr, 0.0, 1.0, 1, d_acc.ptr, d_bon.ptr) == 0
    assert int(d_acc.download_i32((1,))[0]) == 7 and int(d_bon.download_i64((1,))[0]) == int(argmaxes[7])
    d_dr_all.free()
    print("  PASS [bl_spec_sample_block greedy partial & full acceptance]")

    # 1c. Exact Leviathan/Chen rejection sampling distribution check!
    # 6-token peaked distribution at T=0.8, top_p=0.92, with a deliberately suboptimal draft token d=1.
    # Marginal P(emitted token at slot 0 == k) MUST match exact target nucleus p(k)!
    row0 = np.full((1, V), -50.0, dtype=np.float32)
    base_logits = np.array([2.2, 1.8, 1.4, 1.0, 0.5, -2.0], dtype=np.float32)
    row0[0, :6] = base_logits
    T = 0.8
    top_p = 0.92
    # Exact FP64 nucleus distribution
    ex = np.exp((base_logits.astype(np.float64) - base_logits.max()) / T)
    p_full = ex / ex.sum()
    order = np.argsort(-p_full)
    csum = np.cumsum(p_full[order])
    # Binary search threshold puts tokens with mass <= top_p + boundary token inside nucleus
    k_keep = int(np.searchsorted(csum, top_p)) + 1
    p_true = np.zeros(6, dtype=np.float64)
    p_true[order[:k_keep]] = p_full[order[:k_keep]]
    p_true /= p_true.sum()

    logits_s = np.repeat(row0, 2, axis=0)
    d_logs = tk.GpuBuf.from_array(lib, logits_s)
    d_d1 = tk.GpuBuf.from_array(lib, np.array([1], dtype=np.int64))  # draft token 1
    counts = np.zeros(6, dtype=np.int64)
    N = 4000
    for trial in range(N):
        assert lib.bl_spec_sample_block(d_logs.ptr, 2, V, d_d1.ptr, T, top_p, 100003 + trial * 97, d_acc.ptr, d_bon.ptr) == 0
        a = int(d_acc.download_i32((1,))[0])
        b = int(d_bon.download_i64((1,))[0])
        tok = 1 if a >= 1 else b
        assert 0 <= tok < 6, f"unexpected out-of-nucleus tok={tok}"
        counts[tok] += 1
    p_emp = counts / float(N)
    max_err = float(np.max(np.abs(p_emp - p_true)))
    print(f"  PASS [bl_spec_sample_block exact target dist N={N}] max_prob_err={max_err:.4f} (emp={np.round(p_emp,3)} vs true={np.round(p_true,3)})")
    assert max_err < 0.025, f"distribution drift too large: {max_err} ({p_emp} vs {p_true})"

    # Pin the seeded rejection position and correction token against the
    # launch build (6011bea). Each case has one flat 200,058-token row,
    # overflowing the fast nucleus list. All earlier rows accept.
    vocab = 200058
    expected = (146703, 66586, 172363, 162128, 94835, 17040, 182431, 6479)
    proposals = tk.GpuBuf.from_array(lib, np.arange(7, dtype=np.int64))
    for row, want in enumerate(expected):
        scores = np.zeros((8, vocab), dtype=np.float32)
        np.fill_diagonal(scores, 40.)
        scores[row, :] = 0.
        d_scores = tk.GpuBuf.from_array(lib, scores)
        assert lib.bl_spec_sample_block(d_scores.ptr, 8, vocab, proposals.ptr, .7, .95, 1234,
                                        d_acc.ptr, d_bon.ptr) == 0
        got = (int(d_acc.download_i32((1,))[0]), int(d_bon.download_i64((1,))[0]))
        assert got == (row, want), (row, want, got)
        # Every partial width either finalizes the very same correction
        # or requests a full replay. Never read logits beyond the cutoff.
        for width in range(1, 9):
            d_width = tk.GpuBuf.from_array(lib, np.array([width], dtype=np.int64))
            assert lib.bl_sample_round(d_scores.ptr, 8, vocab, proposals.ptr, .7, .95, 1234,
                                       d_acc.ptr, d_bon.ptr, d_width.ptr) == 0
            partial = (int(d_acc.download_i32((1,))[0]), int(d_bon.download_i64((1,))[0]))
            expected_pair = (row, want) if width > row else (width, -2)
            assert partial == expected_pair, (row, width, partial)
            d_width.free()
        d_scores.free()
    d_ties = tk.GpuBuf.from_array(lib, np.zeros((8, 512), dtype=np.float32))
    assert lib.bl_spec_sample_block(d_ties.ptr, 8, 512, proposals.ptr, 0., 1., 1234,
                                    d_acc.ptr, d_bon.ptr) == 0
    assert d_acc.download_i32((1,))[0] == 1 and d_bon.download_i64((1,))[0] == 0
    proposals.free()
    d_ties.free()
    print("  PASS [seeded 200,058-way ties, first rejection, all accepted, greedy tie order]")

    for buf in [d_log, d_dr, d_acc, d_bon, d_logs, d_d1]:
        buf.free()


def test_tokenizer_parity():
    print("\n== 2. Testing native Blood o200k BPE tokenizer vs HuggingFace AutoTokenizer ==")
    from transformers import AutoTokenizer
    hf_tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    cases = [
        "Hello, world!",
        "getElementById HTMLParser URL_path snake_case_123",
        "don't I'm DON'T We've they'll she'd you're It's",
        "12345 123 3.14159 0xDEADBEEF",
        "   \n\n  foo   bar\t\tbaz  ",
        " 'hello \"world\" (test) [0] {a: 1}",
        "https://example.com/v1/chat/completions?foo=bar&x=1",
        "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
        "café naïve Übung 日本語テスト 🔥🚀",
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hello!<|end_message|>",
        "<|message_system|><|content_text|>You are terse.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>Write a C++20 Red-Black tree.<|end_message|>",
    ]
    # Run each via bloodling tokenize
    mismatches = 0
    for idx, text in enumerate(cases):
        want = hf_tok.encode(text, add_special_tokens=False)
        proc = subprocess.run([str(BIN), "tokenize", MODEL_DIR, text], capture_output=True, text=True)
        assert proc.returncode == 0, f"tokenize failed on case {idx}: {proc.stderr}"
        line = proc.stdout.strip()
        got = [int(x) for x in line.split(",") if x] if line else []
        if got != want:
            mismatches += 1
            print(f"  MISMATCH case {idx} ({text!r}):\n    got ={got}\n    want={want}")
    assert mismatches == 0, f"Tokenizer parity failed on {mismatches}/{len(cases)} cases!"
    print(f"  PASS [native Blood o200k BPE tokenizer] {len(cases)}/{len(cases)} exact token-ID matches vs AutoTokenizer!")


def http_json(path, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(BASE_URL + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def http_sse(payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE_URL + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    t0 = time.perf_counter()
    t_first = None
    t_last = None
    reas, cont = [], []
    finish = None
    usage = None
    got_done = False
    with urllib.request.urlopen(req, timeout=180) as r:
        assert r.status == 200
        for raw in r:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                got_done = True
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            chs = ev.get("choices") or []
            if not chs:
                continue
            ch = chs[0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if rc or ct:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
            if rc:
                reas.append(rc)
            if ct:
                cont.append(ct)
    t1 = time.perf_counter()
    return {
        "reasoning": "".join(reas),
        "content": "".join(cont),
        "finish": finish,
        "usage": usage,
        "done": got_done,
        "ttft_ms": (t_first - t0) * 1000.0 if t_first else None,
        "decode_s": (t_last - t_first) if (t_first and t_last and t_last > t_first) else None,
        "wall_s": t1 - t0,
    }


def test_live_server():
    print(f"\n== 3. Testing live `bloodling serve` OpenAI endpoint on {BASE_URL} ==")
    env = os.environ.copy()
    cuda_dir = os.path.expanduser("~/inkling-2-mini-abliterated-ingine/.cuda-toolkit/nvidia/cu13")
    env["LD_LIBRARY_PATH"] = f"{ROOT}/cuda/build:{cuda_dir}/lib:" + env.get("LD_LIBRARY_PATH", "")
    srv = subprocess.Popen(
        [str(BIN), "serve", MODEL_DIR, DFLASH_DIR, str(PORT), "fp8", "127.0.0.1", "8192"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
    )
    try:
        # Wait for /health ready
        ready = False
        for _ in range(180):
            if srv.poll() is not None:
                out = srv.stdout.read()
                raise RuntimeError(f"bloodling serve exited early (rc={srv.returncode}):\n{out}")
            try:
                st, h = http_json("/health")
                if st == 200 and h.get("status") == "ok":
                    ready = True
                    print(f"  PASS [GET /health] {h}")
                    break
            except Exception:
                time.sleep(0.25)
        assert ready, "bloodling serve did not become healthy in time"

        # GET /v1/models
        st, mods = http_json("/v1/models")
        assert st == 200 and mods["data"][0]["id"] == "Inkling-2-Mini"
        print(f"  PASS [GET /v1/models] id={mods['data'][0]['id']}")

        # Non-streaming greedy with reasoning_effort=low (checks thinking + answer split!)
        st, resp = http_json("/v1/chat/completions", {
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "What is 17 * 23? Reply with the number."}],
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
            "stream": False,
        })
        assert st == 200
        msg = resp["choices"][0]["message"]
        print(f"  PASS [non-stream T=0 reasoning=low] finish={resp['choices'][0]['finish_reason']} usage={resp['usage']}")
        print(f"       reasoning={msg.get('reasoning_content','')[:80]!r} | content={msg.get('content','')[:80]!r}")
        assert "391" in msg.get("content", ""), f"expected 391 in answer, got: {msg}"

        # Streaming SSE with stop sequence & reasoning_effort=none
        r_stop = http_sse({
            "model": "Inkling-2-Mini",
            "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
            "temperature": 0.0,
            "max_tokens": 64,
            "reasoning_effort": "none",
            "stop": ["5"],
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert r_stop["done"] and r_stop["finish"] == "stop" and "5" not in r_stop["content"]
        print(f"  PASS [SSE stream + stop=['5']] content={r_stop['content']!r} usage={r_stop['usage']}")

        # Multi-turn + sampled (T=0.6, top_p=0.9) SSE streaming!
        r_samp = http_sse({
            "model": "Inkling-2-Mini",
            "messages": [
                {"role": "system", "content": "You are a concise systems engineer."},
                {"role": "user", "content": "Remember the codeword: SEQUOIA-42."},
                {"role": "assistant", "content": "Got it, codeword SEQUOIA-42 stored."},
                {"role": "user", "content": "What was the codeword, and explain in 2 sentences why L2 cache hints matter on Blackwell?"},
            ],
            "temperature": 0.6,
            "top_p": 0.9,
            "seed": 42,
            "max_tokens": 256,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        })
        assert r_samp["done"] and "SEQUOIA-42" in r_samp["content"]
        print(f"  PASS [multi-turn sampled T=0.6 SSE] content={r_samp['content'][:110]!r} usage={r_samp['usage']}")

        # Live HTTP SSE benchmark on matched greedy_512 and sampled_512 (exact bench_inkling_5090 prompts!)
        for label, temp, top_p in [("LIVE_HTTP_GREEDY_512", 0.0, 1.0), ("LIVE_HTTP_SAMPLED_512", 0.7, 0.95)]:
            tot_c, tot_d = 0, 0.0
            print(f"\n  --- {label} (T={temp}, top_p={top_p}) ---")
            for name, prompt in PROMPTS:
                res = http_sse({
                    "model": "Inkling-2-Mini",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 512,
                    "temperature": temp,
                    "top_p": top_p,
                    "seed": 1234,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                })
                ct = res["usage"]["completion_tokens"]
                tps = (ct - 1) / res["decode_s"] if (res["decode_s"] and ct > 1) else 0.0
                tot_c += ct
                tot_d += res["decode_s"] or 0.0
                print(f"    {name:14s}: comp={ct:3d} reas={res['usage']['completion_tokens_details']['reasoning_tokens']:3d} ttft={res['ttft_ms']:5.1f}ms post_first={tps:6.1f} tok/s")
            print(f"  >>> {label} AGGREGATE ({tot_c} tokens, excluding first per request): {(tot_c - len(PROMPTS)) / tot_d:.2f} tok/s <<<")

    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()


def main():
    test_gpu_sampler()
    test_tokenizer_parity()
    test_live_server()
    print("\nALL BLOODLING OPENAI SERVER & TOKENIZER TESTS PASSED!")


if __name__ == "__main__":
    main()
