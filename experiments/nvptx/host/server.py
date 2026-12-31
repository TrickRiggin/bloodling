"""Keep the public API, chat parser, tokenizer, stop handling and cache policy.
Only the GPU setup, clock and inference entry points differ from the release.
"""

import re


def server_code(code):
    def replace(old, new):
        nonlocal code
        if code.count(old) != 1:
            raise ValueError(f"Unexpected server.blood: {old!r}")
        code = code.replace(old, new)

    replace("std.sys.Clock, BlCuda }", "std.sys.Clock, std.os.Libc }")
    replace(
        "fails { std.sys.IoError, LoadError, ParseError }",
        "fails { std.sys.IoError, LoadError, ParseError, std.gpu.Error, std.os.Errno }",
    )
    replace(
        "    let t0 = BlCuda.timer_ns()", "    let g = open_backend()?\n    let t0 = std.perf.now_ns()"
    )
    code = code.replace("BlCuda.timer_ns()", "std.perf.now_ns()")
    code = re.sub(r"BlCuda\.(alloc|free)\((\w+)\)", r"ng_\1(\2)?", code)
    begin = code.index("    let warm_prompt =")
    end = code.index("    let addr =", begin)
    code = (
        code[:begin]
        + """    dfs.d_anchor = b8.d_tokens
    dfs.d_frontier = b8.d_pos
    dfs.d_drafts = b8.d_tokens+8
    let graphs = record_spec(g,w,st,b8,plan,df,dfs,true)?
    record_prompt(g,w,st,mut b_pf,b1,plan)?
    let warm_prompt = render_chat_prompt(tok, [ChatMessage { role: "user", content: "Hi", reasoning_content: "", name: "" }], "0")
    let _ = prefill_from_prefix(g,w,st,b1,b_pf,plan,df,dfs,warm_prompt,0,false,0,0.0,1.0,1,d_acc,d_bon)?
    finish_stream(g)?
    let name = g.device.name()
    std.sys.Stdio.write_out("[bloodling] Blood GPU graphs ready on $name: prefix_cache=$cache_enabled adaptive=true max_ctx=$max_ctx chunk=$PREFILL_CHUNK\\n")?

"""
        + code[end:]
    )
    replace("let anchor = prefill_from_prefix(", "let anchor = prefill_from_prefix(g,")
    replace(
        "run_round(w, st, b8, plan, df, dfs, anchor, spos,",
        "run_native_round(g, graphs, st, b8, anchor, spos,",
    )
    replace(
        "e => { prefill_error = e.msg; 0 }",
        "LoadError { msg } => { prefill_error = msg; 0 },\n                    e => { prefill_error = e.message(); 0 }",
    )
    begin = code.index("                    spec_rollback_to(st,")
    end = code.index("                    spos +=", begin)
    code = (
        code[:begin]
        + """                    save_context(g,st,df,dfs,b8,spos,n_commit,true) catch {
                        e => { gpu_error = e.msg; break }
                    }
"""
        + code[end:]
    )
    code = code.replace(
        "e => { gpu_error = e.msg; break }",
        "LoadError { msg } => { gpu_error = msg; break },\n                        e => { gpu_error = e.message(); break }",
    )
    replace(
        "    let _ = ng_free(d_acc)?",
        "    for handle in graphs { release_graph(g,handle)? }\n    let _ = ng_free(d_acc)?",
    )
    code = re.sub(r"\n    (free_\w+\(\w+\))", r"\n    \1?", code)
    replace("    free_weights(w)?", "    free_weights(w)?\n    close_backend(g)?")
    if "BlCuda" in code:
        raise ValueError("Unexpected GPU call in server.blood")
    return code
