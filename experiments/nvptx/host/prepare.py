"""Assemble a throwaway Blood package from the same checkout as the CUDA server.

Keep the shared layer order, checkpoint parser, tokenizer, HTTP protocol and cache
policy in the release files. The GPU variant replaces BlCuda operations with
typed launches. The reference variant keeps them, changing only the benchmark
entry point. This adapter is specific to the source layout in this checkout.
"""

import argparse
import re
import shutil
from pathlib import Path

here = Path(__file__).resolve().parent
lab = here.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("root", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--spec", action="store_true")
parser.add_argument("--cuda", action="store_true")
parser.add_argument("--server", action="store_true")
parser.add_argument("--prefill", action="store_true")
args = parser.parse_args()
if sum((args.prefill, args.spec, args.server)) > 1:
    parser.error("select one entry point")
if args.prefill:
    args.spec = True
if args.server:
    if args.cuda:
        parser.error("use the release server for the CUDA test")
    args.spec = True
root, out = args.root.resolve(), args.out.resolve()
out.mkdir(parents=True, exist_ok=False)


def source(name):
    return (root / name).read_text().replace("namespace bloodling", "namespace lab")


def put(name, text):
    (out / name).write_text(text)


def device_calls(text):
    # Keep the model's control flow and arguments. Propagate GPU failures
    # to the CLI, even for release code that discards a C return code.
    spans = []
    for match in re.finditer(r"BlCuda\.(\w+)\(", text):
        depth = 1
        end = match.end()
        while depth:
            depth += int(text[end] == "(") - int(text[end] == ")")
            end += 1
        spans.append((match.start(), end, "ng_" + text[match.start() + 7 : end] + "?"))
    for a, b, r in reversed(spans):
        text = text[:a] + r + text[b:]
    return text


def engine():
    # Greedy needs only the per-step path. The draft and API executables
    # also keep the original prefill chunks, tails and checkpoint copies.
    code = source("engine.blood")
    code = (
        code[: code.index("pub fn enable_prefix_cache")]
        + code[code.index("pub fn reset_kv_state") : code.index("pub fn launch_forward_48_prefill")]
    )
    code = code.replace("priv fn launch_forward_rows(", "pub fn launch_forward_rows(")
    code = code[: code.rindex("}") + 1] + "\n"
    if args.spec:
        orig = source("engine.blood")
        pf = orig[
            orig.index("pub fn launch_forward_48_prefill") : orig.index("priv fn capture_prefill_shape")
        ]
        pf = pf[: pf.rindex("}") + 1] + "\n"
        pf += orig[orig.index("priv fn tail_shapes") : orig.index("pub fn capture_prefill_graphs")]
        pf += orig[orig.index("priv fn prefill_chunk") : orig.index("pub fn prefill_prompt_chunked")]
        code = (
            code[: code.index("pub fn reset_kv_state")]
            + orig[orig.index("pub fn enable_prefix_cache") : orig.index("priv fn copy_prefix_range")]
            + code[code.index("pub fn reset_kv_state") :]
        )
        pf += orig[orig.index("priv fn copy_prefix_range") : orig.index("pub fn reset_kv_state")]
        pf += orig[orig.index("pub fn prefill_from_prefix") : orig.index("pub fn spec_rollback_to")]
        pf = pf.replace("priv fn ", "pub fn ")
        if not args.cuda:
            code = code.replace("BlCuda.prefix_bytes()", "PREFIX_BYTES")
            pf = re.sub(r"\bg\b", "exec", pf)
        code += pf
    return code


if args.spec:
    shared = (here / "prompt.blood").read_text()
    if args.cuda:
        shared = shared.replace("g: Native", "g: u64").replace(
            "fails { std.gpu.Error, LoadError }", "needs { BlCuda } fails { LoadError }"
        )
        shared = re.sub(
            r"(prefill_chunk|prefill_last_head|commit_dflash_context)\(g,([^\n]+?)\)\?",
            r"\1(\2)",
            shared,
        )
    put("prompt.blood", shared)
    variant = "prompt_reference.blood" if args.cuda else "prompt_native.blood"
    put(variant, (here / variant).read_text())

main_file = here / ("spec_main.blood" if args.spec else "main.blood")
if args.prefill:
    main_file = here / "prefill_main.blood"
df = source("dflash.blood")
df = df[: df.index("pub fn capture_dflash_graph")]
df = df[: df.rindex("}") + 1] + "\n"
if args.cuda:
    if args.spec:
        put("dflash.blood", df)
        put("spec_reference.blood", (here / "spec_reference.blood").read_text())
    manifest = (
        source("package.blood")
        .replace('"bloodling"', '"lab"')
        .replace('"bloodling.main"', '"lab.main"')
    )
    (out / "cuda/build").mkdir(parents=True, exist_ok=True)
    shutil.copy2(root / "cuda/build/libbloodling_cuda.so", out / "cuda/build")
    put("package.blood", manifest)
    for name in (
        "config.blood",
        "cuda_ffi.blood",
        "safetensors.blood",
        "weights.blood",
        "tokenizer.blood",
    ):
        put(name, source(name))
    put("engine.blood", engine())
    put("reference.blood", (here / "reference.blood").read_text())
    main = main_file.read_text().replace(", std.gpu.Error, std.os.Errno", "")
    main = main.replace(
        "provide { std.os.Libc } { load_inkling_weights(args[0], true)? }",
        "load_inkling_weights(args[0], true)?",
    )
    main = (
        main.replace("provide { std.sys.Host } {", "provide { std.sys.Host } { provide { BlCuda } {")
        + "}\n"
    )
    main = main.replace(
        "provide { std.os.Libc } { load_dflash_weights(args[4], true)? }",
        "load_dflash_weights(args[4], true)?",
    )
    main = main.replace(
        "provide { std.os.Libc } { load_dflash_weights(args[1], true)? }",
        "load_dflash_weights(args[1], true)?",
    )
    main = re.sub(r"((?:free|reset)_\w+\(\w+\))\?", r"\1", main)
    main = main.replace("prefill_from_prefix(g,", "prefill_from_prefix(")
    put("main.blood", main)
    raise SystemExit

manifest = (lab / "package.blood").read_text()
if args.server:
    manifest = manifest.replace(".Clock]", ".Clock, .Net]")
put("package.blood", manifest)
put("config.blood", source("config.blood"))
put("memory.blood", (here / "memory.blood").read_text())
sf = source("safetensors.blood").replace("pub mmap_handle: u64", "pub mmap_handle: [u8]")
a = sf.index("pub fn open_safetensors(")
b = sf.index("pub fn tensor_bytes(", a)
sf = (
    sf[:a]
    + """pub fn parse_checkpoint(data: [u8]) -> SafetensorsFile fails { ParseError } {
    if data.len() < 8 { fail ParseError { msg: "truncated safetensors file" } }
    let size = 0u64
    for i in 0u64..8u64 { size |= data[i].to_u64() << (i * 8) }
    if size > data.len() - 8 { fail ParseError { msg: "truncated safetensors header" } }
    let tensors = parse_safetensors_header(data[8..8+size])?
    SafetensorsFile { mmap_handle: data, file_size: data.len(), data_base: size+8, tensors }
}

"""
    + sf[b:]
)
put("safetensors.blood", sf)


def convert_weights(w):
    # Map the same files through std.os. The original byte ranges are
    # retained, including the checkpoint bounds checks in memory.blood.
    w = w.replace(" needs { BlCuda } fails { LoadError }", " fails { LoadError, std.gpu.Error }")
    w = w.replace(
        " needs { BlCuda } fails { LoadError, ParseError }",
        " needs { std.os.Libc } fails { LoadError, ParseError, std.gpu.Error, std.os.Errno }",
    )
    w = w.replace(" needs { BlCuda } {", " fails { std.gpu.Error } {")
    w = w.replace(
        "    let sf = open_safetensors(st_path)?\n    defer { let _ = BlCuda.mmap_close(sf.mmap_handle) }",
        """    let file = std.os.mmap_ro(st_path)?
    defer { std.ReadMap.close(move file) catch { err => { assert false } } }
    let sf = parse_checkpoint(file.view_of())?""",
    )
    return device_calls(w)


put("weights.blood", convert_weights(source("weights.blood")))
if args.spec:
    pre, body = df.split("pub fn commit_dflash_context(")
    body = "pub fn commit_dflash_context(" + body
    body = body.replace("needs { BlCuda } {", "fails { std.gpu.Error } {")
    body = re.sub(r"ng_(\w+)\(", r"ng_\1(g, ", device_calls(body))
    for op in ("commit_dflash_context", "launch_dflash_draft"):
        body = body.replace(f"fn {op}(", f"fn {op}(g: Native, ")
    put("dflash.blood", convert_weights(pre) + body)
    for name in ("spec_native.blood", "draft_dispatch.blood", "round.blood"):
        put(name, (here / name).read_text())
put("tokenizer.blood", source("tokenizer.blood"))
main = main_file.read_text()
e = engine()
e = e.replace("needs { BlCuda } fails { LoadError }", "fails { LoadError, std.gpu.Error }")
e = e.replace("needs { BlCuda } {", "fails { std.gpu.Error } {")
pre, body = e.split("pub fn launch_forward_48(")
body = "pub fn launch_forward_48(" + body
body = device_calls(body)
body = re.sub(r"ng_(\w+)\(", r"ng_\1(g, ", body)
body = body.replace("fn launch_forward_48(w:", "fn launch_forward_48(g: Native, w:")
body = body.replace("fn launch_forward_rows(w:", "fn launch_forward_rows(g: Native, w:")
body = body.replace(
    "launch_forward_rows(w, st, b, plan, b.m)", "launch_forward_rows(g, w, st, b, plan, b.m)?"
)
for name in (
    "launch_forward_48_prefill",
    "prefill_chunk",
    "prefill_last_head",
    "prefill_from_prefix",
    "save_boundary",
    "copy_prefix_range",
):
    body = body.replace("fn " + name + "(", "fn " + name + "(g: Native, ")
for name in (
    "prefill_chunk",
    "prefill_last_head",
    "copy_prefix_range",
    "save_boundary",
    "commit_dflash_context",
):
    body = re.sub(r"(?<!fn )" + name + r"\(([^\n]*?)\)(?= != 0|\?)", r"" + name + r"(g, \1)", body)
    body = re.sub(r"(?<!fn )" + name + r"\(([^\n]*?)\) != 0", name + r"(\1)? != 0", body)
body = body.replace(
    "prefill_chunk(w, st, b_pf, b1, plan, pos, n, m_chunk)",
    "prefill_chunk(g, w, st, b_pf, b1, plan, pos, n, m_chunk)?",
)
body = body.replace(
    "launch_forward_48_prefill(w, st, b_pf, b1, plan, m, false)",
    "launch_forward_48_prefill(g, w, st, b_pf, b1, plan, m, false)?",
)
put("engine.blood", device_calls(pre) + body)
for name in ("dispatch.blood", "native.blood", "cache_dispatch.blood"):
    put(name, (here / name).read_text())
for name in sorted((lab / "gpu").glob("*.blood")):
    put(name.name, name.read_text())
if args.server:
    from server import server_code

    main = (here / "server_main.blood").read_text()
    put("server.blood", server_code(source("server.blood")))
put("main.blood", main)


# Fail at staging if a new release adds native-library calls that have
# not been ported. Merely copying the default manifest is never a fallback.
for path in out.glob("*.blood"):
    if re.search(
        r"\bBlCuda\s*\.|libbloodling_cuda|\bbl_\w+\s*\(", re.sub(r"//[^\n]*", "", path.read_text())
    ):
        raise ValueError(f"Unconverted CUDA API in {path}")
