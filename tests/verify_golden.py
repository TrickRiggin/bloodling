#!/usr/bin/env python3
"""
Verify Bloodling end-to-end on Oak RTX 5090 against Inkling 2 Mini PyTorch golden reference
(`orig_kv16_chat.json`):
  1. Prefill top-1 token ID and top logit value
  2. All 32/32 greedy decode tokens match PyTorch reference
  3. M=8 single-call speculative verify matches 8x M=1 sequential decode (0/8 mismatches)
  4. Reports Eager vs CUDA Graph M=1 decode tok/s
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = os.environ.get("INKLING_MODEL_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini"))
GOLDEN_JSON = os.environ.get(
    "INKLING_GOLDEN_JSON",
    os.path.expanduser("~/inkling-2-mini-abliterated-ingine/native/tests/golden/model/orig_kv16_chat.json"),
)
DENSE_MODE = sys.argv[1] if len(sys.argv) > 1 else "fp8"
USE_SPEC = "--spec" in sys.argv
DFLASH_DIR = os.environ.get("INKLING_DFLASH_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini-DFlash2"))


def main():
    with open(GOLDEN_JSON, "r", encoding="utf-8") as f:
        g = json.load(f)

    prompt_ids = g["prompt_ids"]
    want_greedy = g["greedy_tokens"]  # len 33: [prefill_top1, step1, ..., step32]
    want_prefill_top1 = g["prefill"]["top_ids"][0]
    want_prefill_logit = g["prefill"]["top_logits"][0]

    prompt_csv = ",".join(str(x) for x in prompt_ids)
    bin_path = ROOT / "bloodling_bin"
    if USE_SPEC:
        cmd = [str(bin_path), "spec", MODEL_DIR, DFLASH_DIR, prompt_csv, "32", DENSE_MODE, "1", "0"]
    else:
        cmd = [str(bin_path), "verify", MODEL_DIR, prompt_csv, "32", DENSE_MODE]
    print(f"[verify_golden] running: {' '.join(cmd[:3])} <{len(prompt_ids)} prompt toks> 32 {DENSE_MODE} (spec={USE_SPEC})")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout)
    if proc.stderr:
        print(proc.stderr, file=sys.stderr)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

    got_greedy = None
    got_prefill_top1 = None
    got_prefill_logit = None
    spec_mismatch = None
    for line in proc.stdout.splitlines():
        if line.startswith("PREFILL_TOP1="):
            parts = line.split()
            got_prefill_top1 = int(parts[0].split("=")[1])
            got_prefill_logit = float(parts[1].split("=")[1])
        elif line.startswith("GREEDY_TOKENS="):
            got_greedy = [int(x) for x in line.split("=", 1)[1].split(",") if x]
        elif line.startswith("SPEC_M8_PARITY_MISMATCHES="):
            spec_mismatch = line.split("=", 1)[1]
        elif line.startswith("SPEC_LOSSLESS_MISMATCHES="):
            spec_mismatch = line.split("=", 1)[1]

    assert got_greedy is not None, "missing GREEDY_TOKENS output"
    matches = sum(1 for a, b in zip(got_greedy, want_greedy) if a == b)
    total = len(want_greedy)
    if total != 33 or len(got_greedy) != total:
        sys.exit(f"Expected 33 greedy tokens. Reference has {total}, engine returned {len(got_greedy)}.")

    print("=== GOLDEN PARITY REPORT ===")
    if not USE_SPEC:
        print(f"  Prefill top-1:  got={got_prefill_top1} (logit={got_prefill_logit:.4f}) | want={want_prefill_top1} (logit={want_prefill_logit:.4f})")
    print(f"  Greedy match:   {matches}/{total}")
    print(f"  Spec check:     {spec_mismatch}")
    if not USE_SPEC and got_prefill_top1 != want_prefill_top1:
        sys.exit("Prefill top-1 mismatch")
    if matches < total:
        for i, (a, b) in enumerate(zip(got_greedy, want_greedy)):
            if a != b:
                print(f"  First divergence at step {i}: got={a}, want={b}")
                break
        sys.exit(1)
    if spec_mismatch != ("0/33" if USE_SPEC else "0/8"):
        print(f"  FAIL: speculative parity mismatch ({spec_mismatch})")
        sys.exit(1)
    print(f"GOLDEN PARITY: PASS ({matches}/{total} exact greedy tokens + {spec_mismatch} spec parity mismatches!)")


if __name__ == "__main__":
    main()
