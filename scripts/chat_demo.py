#!/usr/bin/env python3
"""
Terminal demo for Bloodling (native Blood 0.0.26 + Blackwell CUDA 13.4 engine for Inkling 2 Mini).
Encodes a prompt with Inkling 2 Mini's tokenizer, runs native Bloodling (plain M=1 or DFlash2
parallel block-8 speculative decoding) on the RTX 5090, and decodes the generated tokens.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = os.environ.get("INKLING_MODEL_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini"))
DFLASH_DIR = os.environ.get("INKLING_DFLASH_DIR", os.path.expanduser("~/models/hf/Inkling-2-Mini-DFlash2"))


def main():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    args = sys.argv[1:]
    steps = "128"
    mode = "spec"
    if args and args[0] == "--plain":
        mode = "verify"
        args = args[1:]
    prompt = " ".join(args) if args else "Write a clean Python function to find the longest palindromic substring and explain its time complexity."

    # Inkling 2 Mini chat framing (matches official orig_kv16_chat.json)
    chat_text = f"<|start|>user<|message|>{prompt}<|end|><|start|>assistant"
    ids = tok.encode(chat_text, add_special_tokens=True).ids
    csv = ",".join(str(i) for i in ids)

    bin_path = str(ROOT / "bloodling_bin")
    if mode == "spec":
        cmd = [bin_path, "spec", MODEL_DIR, DFLASH_DIR, csv, steps, "fp8", "1", "0"]
    else:
        cmd = [bin_path, "verify", MODEL_DIR, csv, steps, "fp8"]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)

    for line in proc.stdout.splitlines():
        if line.startswith("GREEDY_TOKENS="):
            out_ids = [int(x) for x in line.split("=", 1)[1].split(",") if x]
            print("\n=== BLOODLING OUTPUT ===")
            print(tok.decode(out_ids))
        else:
            print(line)


if __name__ == "__main__":
    main()
