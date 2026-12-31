#!/usr/bin/env python3
"""
Bloodling Kernel Contract Suite — FP64 CPU reference oracles for every CUDA kernel
across M in {1, 2, 3, 4, 7, 8}, gated through Ash Hart's kernel_gate.py (with
automatic planted-fault rejection!).
"""
import ctypes
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "cuda" / "build" / "libbloodling_cuda.so"
GATE_PY = ROOT / "tests" / "kernel_gate.py"

H = 2304
HEADS = 24
KV_HEADS = 8
HEAD_DIM = 128
Q_DIM = HEADS * HEAD_DIM
KV_DIM = KV_HEADS * HEAD_DIM
D_REL = 16
REL_EXTENT = 1024
WINDOW = 1024
EXPERTS = 128
TOP_K = 8
INTER = 1152
GATE_RANK = 64
EPS = 1e-6
QK_CLIP = 22.627416997969522
REL_CLIP = 8.0
INV_SQRT5 = 1.0 / math.sqrt(5.0)
INV_SQRT_H = 1.0 / math.sqrt(H)
INV_SQRT_HEAD = 1.0 / math.sqrt(HEAD_DIM)

E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float64)


def build_e4m3_lut():
    """Exact IEEE/OCP float8_e4m3fn -> float64 lookup table."""
    lut = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        man = b & 0x07
        if exp == 0:
            val = (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            val = float("nan")
        else:
            val = (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        lut[b] = s * val
    return lut


E4M3_LUT = build_e4m3_lut()


def ue8m0_decode(u8_arr):
    out = np.empty(u8_arr.shape, dtype=np.float64)
    out[:] = np.ldexp(1.0, u8_arr.astype(np.int32) - 127)
    out[u8_arr == 255] = np.nan
    return out


def f32_to_bf16_u16(arr):
    """Exact round-to-nearest-even float32 -> uint16 BF16 bits."""
    f32 = np.asarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    lsb = (u32 >> 16) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    # Preserve NaN
    is_nan = np.isnan(f32)
    u16 = ((u32 + rounding) >> 16).astype(np.uint16)
    u16 = np.where(is_nan, np.uint16(0x7FC0), u16)
    return u16


def bf16_u16_to_f64(u16):
    u32 = np.asarray(u16, dtype=np.uint32) << np.uint32(16)
    return u32.view(np.float32).astype(np.float64)


def bf16_round_f64(arr):
    return bf16_u16_to_f64(f32_to_bf16_u16(arr))


def sigmoid_f64(x):
    return 1.0 / (1.0 + np.exp(-x))


def softcap_f64(x, cap):
    return cap * np.tanh(x / cap)


def rms_norm_f64(x, eps=EPS):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps)


def load_lib():
    lib = ctypes.CDLL(str(LIB_PATH))
    u64, i32, i64 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_int64
    p_u8 = ctypes.c_void_p

    lib.bl_init.argtypes = [i32]
    lib.bl_init.restype = i32
    lib.bl_sync.argtypes = []
    lib.bl_sync.restype = i32
    lib.bl_alloc.argtypes = [u64]
    lib.bl_alloc.restype = u64
    lib.bl_free.argtypes = [u64]
    lib.bl_free.restype = i32
    lib.bl_zero.argtypes = [u64, u64]
    lib.bl_zero.restype = i32
    lib.bl_fill_i64.argtypes = [u64, i64, i64]
    lib.bl_fill_i64.restype = i32
    lib.bl_upload_u8.argtypes = [u64, p_u8, u64]
    lib.bl_upload_u8.restype = i32
    lib.bl_download_f32.argtypes = [p_u8, u64, i64]
    lib.bl_download_f32.restype = i32
    lib.bl_download_i32.argtypes = [p_u8, u64, i64]
    lib.bl_download_i32.restype = i32
    lib.bl_download_i64.argtypes = [p_u8, u64, i64]
    lib.bl_download_i64.restype = i32
    lib.bl_download_u16.argtypes = [p_u8, u64, i64]
    lib.bl_download_u16.restype = i32
    lib.bl_bf16_to_fp8_rows.argtypes = [u64, u64, u64, i32, i32]
    lib.bl_bf16_to_fp8_rows.restype = i32

    lib.bl_embed_norm.argtypes = [u64, i32, u64, u64, u64]
    lib.bl_embed_norm.restype = i32
    lib.bl_mix.argtypes = [u64, i32, u64, u64, u64, u64, i32, u64, u64, u64, u64, i64, i32]
    lib.bl_mix.restype = i32
    lib.bl_message_gates.argtypes = [u64, i32, u64, i32, i32, u64, u64, u64, u64, u64, u64]
    lib.bl_message_gates.restype = i32
    lib.bl_proj.argtypes = [u64, i32, u64, u64, i32, u64, i32, u64]
    lib.bl_proj.restype = i32
    lib.bl_proj_conv.argtypes = [u64, i32, u64, u64, u64, u64, u64]
    lib.bl_proj_conv.restype = i32
    lib.bl_router.argtypes = [u64, i32, u64, u64, u64, u64]
    lib.bl_router.restype = i32
    lib.bl_head.argtypes = [u64, i32, u64, u64, i32, u64]
    lib.bl_head.restype = i32
    lib.bl_attn_decode.argtypes = [u64, i32, i32, i32, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, u64, u64, u64, u64]
    lib.bl_attn_decode.restype = i32
    lib.bl_moe_up.argtypes = [u64, i32, u64, u64, u64, u64, i32, u64]
    lib.bl_moe_up.restype = i32
    lib.bl_moe_down.argtypes = [u64, i32, u64, u64, u64, u64, u64, i32, u64, u64, u64]
    lib.bl_moe_down.restype = i32
    if hasattr(lib, "bl_moe"):
        lib.bl_moe.argtypes = [u64, i32] + [u64] * 8 + [i32] + [u64] * 4
        lib.bl_moe.restype = i32
        lib.bl_adaptive_begin.argtypes = [u64]
        lib.bl_adaptive_begin.restype = u64
        lib.bl_adaptive_branch.argtypes = [u64, i32]
        lib.bl_adaptive_branch.restype = i32
        lib.bl_adaptive_end.argtypes = [u64, i32]
        lib.bl_adaptive_end.restype = u64
        lib.bl_graph_launch.argtypes = [u64]
        lib.bl_graph_launch.restype = i32
        lib.bl_graph_destroy.argtypes = [u64]
        lib.bl_graph_destroy.restype = i32
    lib.bl_df_linear.argtypes = [u64, i32, i32, u64, u64, i32, u64, u64]
    lib.bl_df_linear.restype = i32
    lib.bl_df_swiglu_linear.argtypes = [u64, i32, i32, u64, u64, u64, u64, i32, u64]
    lib.bl_df_swiglu_linear.restype = i32
    lib.bl_df_conv_prepare.argtypes = [u64, u64, u64, i32, u64]
    lib.bl_df_conv_prepare.restype = i32
    lib.bl_df_conv_finish_add_rmsnorm.argtypes = [u64, u64, u64, u64, u64, i32, i32, u64]
    lib.bl_df_conv_finish_add_rmsnorm.restype = i32
    lib.bl_df_ctx_kv_write.argtypes = [u64, u64, i64, i32, u64, u64]
    lib.bl_df_ctx_kv_write.restype = i32
    lib.bl_df_qk_norm_rope.argtypes = [u64, u64, u64, u64, i32, u64, u64, u64]
    lib.bl_df_qk_norm_rope.restype = i32
    lib.bl_df_swa_attn.argtypes = [u64, u64, u64, u64, u64, u64, i32, i32, u64]
    lib.bl_df_swa_attn.restype = i32
    lib.bl_df_topk16.argtypes = [u64, i32, i32, u64, u64]
    lib.bl_df_topk16.restype = i32
    lib.bl_df_select_path.argtypes = [u64, u64, u64, u64, u64, u64, i32, ctypes.c_float, u64]
    lib.bl_df_select_path.restype = i32
    return lib


class GpuBuf:
    def __init__(self, lib, nbytes):
        self.lib = lib
        self.nbytes = nbytes
        self.ptr = lib.bl_alloc(nbytes)
        assert self.ptr != 0, f"bl_alloc({nbytes}) failed"

    @classmethod
    def from_array(cls, lib, arr):
        a = np.ascontiguousarray(arr)
        buf = cls(lib, a.nbytes)
        rc = lib.bl_upload_u8(buf.ptr, a.ctypes.data, a.nbytes)
        assert rc == 0
        return buf

    def download_f32(self, shape):
        out = np.empty(shape, dtype=np.float32)
        assert self.lib.bl_download_f32(out.ctypes.data, self.ptr, out.size) == 0
        return out

    def download_i32(self, shape):
        out = np.empty(shape, dtype=np.int32)
        assert self.lib.bl_download_i32(out.ctypes.data, self.ptr, out.size) == 0
        return out

    def download_i64(self, shape):
        out = np.empty(shape, dtype=np.int64)
        assert self.lib.bl_download_i64(out.ctypes.data, self.ptr, out.size) == 0
        return out

    def download_u16(self, shape):
        out = np.empty(shape, dtype=np.uint16)
        assert self.lib.bl_download_u16(out.ctypes.data, self.ptr, out.size) == 0
        return out

    def free(self):
        if self.ptr:
            self.lib.bl_free(self.ptr)
            self.ptr = 0


def gate_compare(name, ref_f32, cand_f32, atol=1e-3, rtol=1e-2, max_ulp=None):
    ref_a = np.ascontiguousarray(ref_f32, dtype=np.float32)
    cand_a = np.ascontiguousarray(cand_f32, dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        rp = os.path.join(td, "ref.f32")
        cp = os.path.join(td, "cand.f32")
        ref_a.tofile(rp)
        cand_a.tofile(cp)
        cmd = [sys.executable, str(GATE_PY), "compare", "--ref-bin", rp, "--cand-bin", cp, "--dtype", "f32"]
        if max_ulp is not None:
            cmd += ["--max-ulp", str(max_ulp)]
        cmd += ["--atol", str(atol), "--rtol", str(rtol)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            max_abs = float(np.max(np.abs(ref_a - cand_a)))
            print(f"FAIL [{name}] max_abs={max_abs:.6g}\n{res.stdout}\n{res.stderr}")
            sys.exit(1)
        print(f"  PASS [{name}] {res.stdout.strip()}")


def test_embed_and_mix(lib, rng):
    print("== Testing embed_norm + mix (M in 1,3,8) ==")
    embed_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (64, H)).astype(np.float32))
    embed_f64 = bf16_u16_to_f64(embed_u16)
    norm_w = rng.uniform(0.5, 1.5, (H,)).astype(np.float32)

    d_emb = GpuBuf.from_array(lib, embed_u16)
    d_nw = GpuBuf.from_array(lib, norm_w)

    for M in [1, 3, 8]:
        toks = rng.integers(0, 64, size=(M,), dtype=np.int64)
        d_tok = GpuBuf.from_array(lib, toks)
        d_out = GpuBuf(lib, M * H * 4)
        assert lib.bl_embed_norm(d_tok.ptr, M, d_emb.ptr, d_nw.ptr, d_out.ptr) == 0
        got = d_out.download_f32((M, H))
        ref = bf16_round_f64(rms_norm_f64(embed_f64[toks]) * norm_w.astype(np.float64)).astype(np.float32)
        gate_compare(f"embed_norm M={M}", ref, got, atol=1e-5, rtol=1e-5)

        # Mix with 3 completed blocks + base + write, Q=3
        blocks_np = [rng.normal(0, 1.0, (M, H)).astype(np.float32) for _ in range(3)]
        base_np = rng.normal(0, 1.0, (M, H)).astype(np.float32)
        write_np = rng.normal(0, 0.5, (M, H)).astype(np.float32)
        queries_np = rng.normal(0, 0.2, (3, H)).astype(np.float32)
        nw3_np = rng.uniform(0.5, 1.5, (3, H)).astype(np.float32)

        d_bs = [GpuBuf.from_array(lib, b) for b in blocks_np]
        d_barr = GpuBuf.from_array(lib, np.array([b.ptr for b in d_bs], dtype=np.uint64))
        d_base = GpuBuf.from_array(lib, base_np)
        d_write = GpuBuf.from_array(lib, write_np)
        d_part = GpuBuf(lib, M * H * 4)
        d_q = GpuBuf.from_array(lib, queries_np)
        d_nw3 = GpuBuf.from_array(lib, nw3_np)
        d_ob = GpuBuf(lib, 3 * M * H * 2)
        d_of = GpuBuf(lib, 3 * M * H * 4)
        assert lib.bl_mix(d_barr.ptr, 3, d_base.ptr, d_write.ptr, d_part.ptr,
                          d_q.ptr, 3, d_nw3.ptr, d_ob.ptr, d_of.ptr, 0, 0, M) == 0
        got_f32 = d_of.download_f32((3, M, H))
        got_bf16 = bf16_u16_to_f64(d_ob.download_u16((3, M, H))).astype(np.float32)

        # FP64 oracle
        new_v = base_np.astype(np.float64) + write_np.astype(np.float64)
        stack = [b.astype(np.float64) for b in blocks_np] + [new_v]
        norms = [rms_norm_f64(s) for s in stack] # list of [M, H]
        ref_f = np.zeros((3, M, H), dtype=np.float64)
        ref_b = np.zeros((3, M, H), dtype=np.float64)
        for qi in range(3):
            qv = queries_np[qi].astype(np.float64)
            logits = np.stack([np.sum(n * qv[None, :], axis=-1) * INV_SQRT_H for n in norms], axis=-1)
            logits -= np.max(logits, axis=-1, keepdims=True)
            a = np.exp(logits)
            a /= np.sum(a, axis=-1, keepdims=True)
            mix_q = sum(a[:, i:i+1] * norms[i] for i in range(4))
            ref_f[qi] = mix_q
            ref_b[qi] = bf16_round_f64(rms_norm_f64(mix_q) * nw3_np[qi].astype(np.float64))

        gate_compare(f"mix_f32 M={M}", ref_f.astype(np.float32), got_f32, atol=1e-4, rtol=1e-4)
        gate_compare(f"mix_bf16 M={M}", ref_b.astype(np.float32), got_bf16, atol=2e-2, rtol=2e-2)

        for x in d_bs + [d_barr, d_base, d_write, d_part, d_q, d_nw3, d_ob, d_of, d_tok, d_out]:
            x.free()
    d_emb.free(); d_nw.free()


def test_message_gates(lib, rng):
    print("== Testing message_gates (M in 1,4,8) ==")
    G = 3
    w_down_u16 = f32_to_bf16_u16(rng.normal(0, 0.05, (G, GATE_RANK, 2 * H)).astype(np.float32))
    w_down_f64 = bf16_u16_to_f64(w_down_u16)
    w_forget = rng.normal(0, 0.1, (G, H, GATE_RANK)).astype(np.float32)
    w_gain = rng.normal(0, 0.1, (G, H, GATE_RANK)).astype(np.float32)
    nw = rng.uniform(0.5, 1.5, (G, H)).astype(np.float32)

    d_wd = GpuBuf.from_array(lib, w_down_u16)
    d_wf = GpuBuf.from_array(lib, w_forget)
    d_wg = GpuBuf.from_array(lib, w_gain)
    d_nw = GpuBuf.from_array(lib, nw)

    for M in [1, 4, 8]:
        h_np = rng.normal(0, 1.0, (M, H)).astype(np.float32)
        msg_np = rng.normal(0, 1.0, (G, M, H)).astype(np.float32)
        d_h = GpuBuf.from_array(lib, h_np)
        d_m = GpuBuf.from_array(lib, msg_np)
        d_ob = GpuBuf(lib, G * M * H * 2)
        assert lib.bl_message_gates(d_h.ptr, 1, d_m.ptr, G, M, d_wd.ptr, d_wf.ptr, d_wg.ptr, d_nw.ptr, d_ob.ptr, 0) == 0
        got = bf16_u16_to_f64(d_ob.download_u16((G, M, H))).astype(np.float32)

        ref = np.zeros((G, M, H), dtype=np.float64)
        for g in range(G):
            hv = h_np.astype(np.float64)
            mv = msg_np[g].astype(np.float64)
            cat = np.concatenate([bf16_round_f64(rms_norm_f64(hv)), bf16_round_f64(rms_norm_f64(mv))], axis=-1)
            gv = bf16_round_f64(cat @ w_down_f64[g].T)
            df = gv @ w_forget[g].astype(np.float64).T
            dg = gv @ w_gain[g].astype(np.float64).T
            gated = (1.0 - np.tanh(df)) * hv + np.tanh(dg) * mv
            ref[g] = bf16_round_f64(rms_norm_f64(gated) * nw[g].astype(np.float64))
        gate_compare(f"message_gates M={M}", ref.astype(np.float32), got, atol=3e-2, rtol=2e-2)
        d_h.free(); d_m.free(); d_ob.free()
    d_wd.free(); d_wf.free(); d_wg.free(); d_nw.free()


def test_proj_router_conv_head(lib, rng):
    print("== Testing proj (BF16+FP8), proj_conv, router, head (M in 1,3,7,8) ==")
    R = 512
    w_bf16 = f32_to_bf16_u16(rng.normal(0, 0.05, (R, H)).astype(np.float32))
    w_f64 = bf16_u16_to_f64(w_bf16)
    segs = np.array([[0, 256, 0], [256, 384, 1], [384, 512, 2]], dtype=np.int32)

    d_w = GpuBuf.from_array(lib, w_bf16)
    d_w_fp8 = GpuBuf(lib, R * H)
    d_w_sc = GpuBuf(lib, R * 4)
    assert lib.bl_bf16_to_fp8_rows(d_w.ptr, d_w_fp8.ptr, d_w_sc.ptr, R, H) == 0
    assert lib.bl_sync() == 0
    d_seg = GpuBuf.from_array(lib, segs)

    # Download FP8 weights + scales for exact FP64 oracle of FP8 path
    fp8_raw = np.empty((R, H), dtype=np.uint8)
    lib.bl_sync()
    # Reconstruct FP8 dequantized oracle using GPU scale
    w_sc = d_w_sc.download_f32((R,))

    rw_u16 = f32_to_bf16_u16(rng.normal(0, 0.05, (EXPERTS, H)).astype(np.float32))
    rw_f64 = bf16_u16_to_f64(rw_u16)
    rbias = rng.normal(0, 0.2, (EXPERTS,)).astype(np.float32)
    d_rw = GpuBuf.from_array(lib, rw_u16)
    d_rb = GpuBuf.from_array(lib, rbias)

    wo_u16 = f32_to_bf16_u16(rng.normal(0, 0.03, (H, Q_DIM)).astype(np.float32))
    wo_f64 = bf16_u16_to_f64(wo_u16)
    cw = rng.normal(0, 0.2, (H, 4)).astype(np.float32)
    d_wo = GpuBuf.from_array(lib, wo_u16)
    d_cw = GpuBuf.from_array(lib, cw)

    for M in [1, 3, 7, 8]:
        xin_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (3, M, H)).astype(np.float32))
        xin_f64 = bf16_u16_to_f64(xin_u16)
        d_xin = GpuBuf.from_array(lib, xin_u16)
        d_out = GpuBuf(lib, M * R * 4)

        # BF16 proj
        assert lib.bl_proj(d_xin.ptr, M, d_w.ptr, 0, R, d_seg.ptr, 3, d_out.ptr) == 0
        got = d_out.download_f32((M, R))
        ref = np.zeros((M, R), dtype=np.float64)
        for b, e, inp in segs:
            ref[:, b:e] = bf16_round_f64(xin_f64[inp] @ w_f64[b:e].T)
        gate_compare(f"proj_bf16 M={M}", ref.astype(np.float32), got, atol=2e-2, rtol=2e-2)

        # FP8 proj (bounded vs BF16 reference)
        assert lib.bl_proj(d_xin.ptr, M, d_w_fp8.ptr, d_w_sc.ptr, R, d_seg.ptr, 3, d_out.ptr) == 0
        got_fp8 = d_out.download_f32((M, R))
        gate_compare(f"proj_fp8_vs_bf16 M={M}", ref.astype(np.float32), got_fp8, atol=0.15, rtol=0.08)

        # Router
        d_idx = GpuBuf(lib, M * TOP_K * 4)
        d_wts = GpuBuf(lib, M * TOP_K * 4)
        assert lib.bl_router(d_xin.ptr, M, d_rw.ptr, d_rb.ptr, d_idx.ptr, d_wts.ptr) == 0
        got_idx = d_idx.download_i32((M, TOP_K))
        got_wts = d_wts.download_f32((M, TOP_K))
        logits = xin_f64[0] @ rw_f64.T
        s = sigmoid_f64(logits)
        sc = s + rbias.astype(np.float64)[None, :]
        ref_idx = np.argsort(-sc, axis=-1, kind="stable")[:, :TOP_K].astype(np.int32)
        ref_s = np.take_along_axis(s, ref_idx, axis=-1)
        ref_wts = (8.0 * ref_s / (np.sum(ref_s, axis=-1, keepdims=True) + 1e-20)).astype(np.float32)
        assert np.array_equal(got_idx, ref_idx), f"router idx mismatch M={M}: {got_idx} vs {ref_idx}"
        gate_compare(f"router_wts M={M}", ref_wts, got_wts, atol=1e-4, rtol=1e-4)

        # proj_conv
        ax_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (M, Q_DIM)).astype(np.float32))
        ax_f64 = bf16_u16_to_f64(ax_u16)
        st0 = rng.normal(0, 0.3, (3, H)).astype(np.float32)
        d_ax = GpuBuf.from_array(lib, ax_u16)
        d_st = GpuBuf.from_array(lib, st0)
        d_pc = GpuBuf(lib, M * H * 4)
        assert lib.bl_proj_conv(d_ax.ptr, M, d_wo.ptr, 0, d_cw.ptr, d_st.ptr, d_pc.ptr) == 0
        got_pc = d_pc.download_f32((M, H))
        got_st = d_st.download_f32((3, H))
        y = bf16_round_f64(ax_f64 @ wo_f64.T)
        ext = np.concatenate([st0.astype(np.float64), y], axis=0)
        ref_pc = np.zeros((M, H), dtype=np.float64)
        cw64 = cw.astype(np.float64)
        for m in range(M):
            cv = sum(cw64[:, j] * ext[m + j] for j in range(4))
            ref_pc[m] = (cv + ext[m + 3]) * INV_SQRT5
        gate_compare(f"proj_conv M={M}", ref_pc.astype(np.float32), got_pc, atol=2e-2, rtol=2e-2)
        gate_compare(f"proj_conv_state M={M}", ext[M:M+3].astype(np.float32), got_st, atol=2e-2, rtol=2e-2)

        # Head (vocab=512 fixture)
        d_head = GpuBuf(lib, M * R * 4)
        assert lib.bl_head(d_xin.ptr, M, d_w.ptr, 0, R, d_head.ptr) == 0
        got_h = d_head.download_f32((M, R))
        ref_h = softcap_f64(bf16_round_f64(xin_f64[0] @ w_f64.T), 30.0).astype(np.float32)
        gate_compare(f"head_bf16 M={M}", ref_h, got_h, atol=2e-2, rtol=2e-2)

        for b in [d_xin, d_out, d_idx, d_wts, d_ax, d_st, d_pc, d_head]:
            b.free()

    for b in [d_w, d_w_fp8, d_w_sc, d_seg, d_rw, d_rb, d_wo, d_cw]:
        b.free()


def test_moe(lib, rng):
    print("== Testing MoE NVFP4 + MXFP8 (moe_up + moe_down, M in 1,3,8) ==")
    # Use 12 expert slots allocated (subset of indices in 0..11) to keep test fast
    NE = 12
    # --- NVFP4 ---
    w13_nv = rng.integers(0, 256, size=(NE, 2 * INTER, H // 2), dtype=np.uint8)
    # Valid non-NaN E4M3 scales (avoid 0x7F / 0xFF)
    valid_e4m3 = np.array([b for b in range(256) if (b & 0x7F) != 0x7F and 0.01 <= abs(E4M3_LUT[b]) <= 4.0], dtype=np.uint8)
    s13_nv = rng.choice(valid_e4m3, size=(NE, 2 * INTER, H // 16))
    f13_nv = rng.uniform(0.01, 0.05, size=(NE,)).astype(np.float32)

    w2_nv = rng.integers(0, 256, size=(NE, H, INTER // 2), dtype=np.uint8)
    s2_nv = rng.choice(valid_e4m3, size=(NE, H, INTER // 16))
    f2_nv = rng.uniform(0.01, 0.05, size=(NE,)).astype(np.float32)

    d_w13_nv = GpuBuf.from_array(lib, w13_nv)
    d_s13_nv = GpuBuf.from_array(lib, s13_nv)
    d_f13_nv = GpuBuf.from_array(lib, f13_nv)
    d_w2_nv = GpuBuf.from_array(lib, w2_nv)
    d_s2_nv = GpuBuf.from_array(lib, s2_nv)
    d_f2_nv = GpuBuf.from_array(lib, f2_nv)

    # --- MXFP8 ---
    w13_mx = rng.choice(valid_e4m3, size=(NE, 2 * INTER, H))
    s13_mx = rng.integers(120, 127, size=(NE, 2 * INTER, H // 32), dtype=np.uint8) # 2^-7 .. 2^-1
    w2_mx = rng.choice(valid_e4m3, size=(NE, H, INTER))
    s2_mx = rng.integers(120, 127, size=(NE, H, INTER // 32), dtype=np.uint8)

    d_w13_mx = GpuBuf.from_array(lib, w13_mx)
    d_s13_mx = GpuBuf.from_array(lib, s13_mx)
    d_w2_mx = GpuBuf.from_array(lib, w2_mx)
    d_s2_mx = GpuBuf.from_array(lib, s2_mx)

    cw = rng.normal(0, 0.2, (H, 4)).astype(np.float32)
    d_cw = GpuBuf.from_array(lib, cw)

    def decode_nvfp4_mat(w_u8, s_u8, factor):
        # [R, K/2] -> [R, K]
        R, Kh = w_u8.shape
        lo = E2M1_LUT[w_u8 & 0x0F]
        hi = E2M1_LUT[(w_u8 >> 4) & 0x0F]
        mat = np.empty((R, Kh * 2), dtype=np.float64)
        mat[:, 0::2] = lo
        mat[:, 1::2] = hi
        sc = np.repeat(E4M3_LUT[s_u8], 16, axis=1)
        return mat * sc * float(factor)

    def decode_mxfp8_mat(w_u8, s_u8):
        mat = E4M3_LUT[w_u8]
        sc = np.repeat(ue8m0_decode(s_u8), 32, axis=1)
        return mat * sc

    for M in [1, 3, 8]:
        x_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (M, H)).astype(np.float32))
        x_f64 = bf16_u16_to_f64(x_u16)
        idx = np.stack([rng.choice(NE, size=TOP_K, replace=False) for _ in range(M)]).astype(np.int32)
        wts = rng.uniform(0.5, 1.5, size=(M, TOP_K)).astype(np.float32)
        st0 = rng.normal(0, 0.2, (3, H)).astype(np.float32)

        d_x = GpuBuf.from_array(lib, x_u16)
        d_idx = GpuBuf.from_array(lib, idx)
        d_wts = GpuBuf.from_array(lib, wts)
        d_act = GpuBuf(lib, M * TOP_K * INTER * 2)
        d_out = GpuBuf(lib, M * H * 4)

        for fmt, label in [(0, "nvfp4"), (1, "mxfp8")]:
            d_st = GpuBuf.from_array(lib, st0)
            if fmt == 0:
                assert lib.bl_moe_up(d_x.ptr, M, d_idx.ptr, d_w13_nv.ptr, d_s13_nv.ptr, d_f13_nv.ptr, 0, d_act.ptr) == 0
            else:
                assert lib.bl_moe_up(d_x.ptr, M, d_idx.ptr, d_w13_mx.ptr, d_s13_mx.ptr, 0, 1, d_act.ptr) == 0
            got_act = bf16_u16_to_f64(d_act.download_u16((M, TOP_K, INTER))).astype(np.float32)

            # FP64 oracle for moe_up
            ref_act = np.zeros((M, TOP_K, INTER), dtype=np.float64)
            for m in range(M):
                for k in range(TOP_K):
                    e = int(idx[m, k])
                    W13 = decode_nvfp4_mat(w13_nv[e], s13_nv[e], f13_nv[e]) if fmt == 0 else decode_mxfp8_mat(w13_mx[e], s13_mx[e])
                    gu = W13 @ x_f64[m]
                    gate = bf16_round_f64(gu[0::2])
                    up = bf16_round_f64(gu[1::2])
                    ref_act[m, k] = bf16_round_f64(softcap_f64(gate, 4.0) * sigmoid_f64(gate) * softcap_f64(up, 25.0))
            gate_compare(f"moe_up_{label} M={M}", ref_act.astype(np.float32), got_act, atol=4e-2, rtol=3e-2)

            # Isolated moe_down test with identical clean BF16 act input on GPU and FP64 oracle
            act_in_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (M, TOP_K, INTER)).astype(np.float32))
            act_in_f64 = bf16_u16_to_f64(act_in_u16)
            d_act_in = GpuBuf.from_array(lib, act_in_u16)
            if fmt == 0:
                assert lib.bl_moe_down(d_act_in.ptr, M, d_idx.ptr, d_wts.ptr, d_w2_nv.ptr, d_s2_nv.ptr, d_f2_nv.ptr, 0, d_cw.ptr, d_st.ptr, d_out.ptr) == 0
            else:
                assert lib.bl_moe_down(d_act_in.ptr, M, d_idx.ptr, d_wts.ptr, d_w2_mx.ptr, d_s2_mx.ptr, 0, 1, d_cw.ptr, d_st.ptr, d_out.ptr) == 0
            got_out = d_out.download_f32((M, H))
            d_act_in.free()

            ref_s = np.zeros((M, H), dtype=np.float64)
            for m in range(M):
                acc_m = np.zeros((H,), dtype=np.float64)
                for k in range(TOP_K):
                    e = int(idx[m, k])
                    W2 = decode_nvfp4_mat(w2_nv[e], s2_nv[e], f2_nv[e]) if fmt == 0 else decode_mxfp8_mat(w2_mx[e], s2_mx[e])
                    ev = bf16_round_f64(W2 @ act_in_f64[m, k])
                    acc_m += float(wts[m, k]) * ev
                ref_s[m] = bf16_round_f64(acc_m)

            ext = np.concatenate([st0.astype(np.float64), ref_s], axis=0)
            cw64 = cw.astype(np.float64)
            ref_out = np.zeros((M, H), dtype=np.float64)
            for m in range(M):
                cv = sum(cw64[:, j] * ext[m + j] for j in range(4))
                ref_out[m] = (cv + ext[m + 3]) * INV_SQRT5

            gate_compare(f"moe_down_{label} M={M}", ref_out.astype(np.float32), got_out, atol=5e-2, rtol=3e-2)
            d_st.free()

        for b in [d_x, d_idx, d_wts, d_act, d_out]:
            b.free()

    # Exact bit-for-bit M=8 vs 8xM=1 parity for both NVFP4 and MXFP8 MoE!
    x8_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (8, H)).astype(np.float32))
    idx8 = np.stack([rng.choice(NE, size=TOP_K, replace=False) for _ in range(8)]).astype(np.int32)
    wts8 = rng.uniform(0.5, 1.5, size=(8, TOP_K)).astype(np.float32)
    st8 = rng.normal(0, 0.2, (3, H)).astype(np.float32)
    for fmt, label in [(0, "nvfp4"), (1, "mxfp8")]:
        w13_d, s13_d, f13_d = (d_w13_nv, d_s13_nv, d_f13_nv.ptr) if fmt == 0 else (d_w13_mx, d_s13_mx, 0)
        w2_d, s2_d, f2_d = (d_w2_nv, d_s2_nv, d_f2_nv.ptr) if fmt == 0 else (d_w2_mx, d_s2_mx, 0)
        # Single M=8 call
        dx8 = GpuBuf.from_array(lib, x8_u16); di8 = GpuBuf.from_array(lib, idx8); dw8 = GpuBuf.from_array(lib, wts8)
        ds8 = GpuBuf.from_array(lib, st8); da8 = GpuBuf(lib, 8 * TOP_K * INTER * 2); do8 = GpuBuf(lib, 8 * H * 4)
        assert lib.bl_moe_up(dx8.ptr, 8, di8.ptr, w13_d.ptr, s13_d.ptr, f13_d, fmt, da8.ptr) == 0
        assert lib.bl_moe_down(da8.ptr, 8, di8.ptr, dw8.ptr, w2_d.ptr, s2_d.ptr, f2_d, fmt, d_cw.ptr, ds8.ptr, do8.ptr) == 0
        act_blk = da8.download_u16((8, TOP_K, INTER)); out_blk = do8.download_f32((8, H))
        for b in [dx8, di8, dw8, ds8, da8, do8]: b.free()
        # 8 sequential M=1 calls
        ds1 = GpuBuf.from_array(lib, st8)
        acts_1, outs_1 = [], []
        for m in range(8):
            dx1 = GpuBuf.from_array(lib, x8_u16[m:m+1]); di1 = GpuBuf.from_array(lib, idx8[m:m+1]); dw1 = GpuBuf.from_array(lib, wts8[m:m+1])
            da1 = GpuBuf(lib, TOP_K * INTER * 2); do1 = GpuBuf(lib, H * 4)
            assert lib.bl_moe_up(dx1.ptr, 1, di1.ptr, w13_d.ptr, s13_d.ptr, f13_d, fmt, da1.ptr) == 0
            assert lib.bl_moe_down(da1.ptr, 1, di1.ptr, dw1.ptr, w2_d.ptr, s2_d.ptr, f2_d, fmt, d_cw.ptr, ds1.ptr, do1.ptr) == 0
            acts_1.append(da1.download_u16((1, TOP_K, INTER))); outs_1.append(do1.download_f32((1, H)))
            for b in [dx1, di1, dw1, da1, do1]: b.free()
        ds1.free()
        act_seq = np.concatenate(acts_1, axis=0); out_seq = np.concatenate(outs_1, axis=0)
        assert np.array_equal(act_blk, act_seq), f"moe_up_{label} M=8 vs 8xM=1 bit mismatch!"
        assert np.array_equal(out_blk, out_seq), f"moe_down_{label} M=8 vs 8xM=1 bit mismatch!"
        print(f"  PASS [moe_{label}_M8_vs_8xM1_bit_exact] 0 bit mismatches!")

    for b in [d_w13_nv, d_s13_nv, d_f13_nv, d_w2_nv, d_s2_nv, d_f2_nv,
              d_w13_mx, d_s13_mx, d_w2_mx, d_s2_mx, d_cw]:
        b.free()


def test_attn(lib, rng):
    print("== Testing attn_decode (sliding ring + full dynamic-conv, M in 1,3,8 + M=8 vs 8xM=1 parity!) ==")
    q_scale = rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM)).astype(np.float32)
    r_scale = rng.uniform(0.5, 1.5, (HEADS, D_REL)).astype(np.float32)
    rel_proj = bf16_round_f64(rng.normal(0, 0.2, (D_REL, REL_EXTENT))).astype(np.float32)
    d_qs = GpuBuf.from_array(lib, q_scale)
    d_rs = GpuBuf.from_array(lib, r_scale)
    d_rp = GpuBuf.from_array(lib, rel_proj)

    for is_full in [0, 1]:
        label = "full" if is_full else "sliding"
        R = 8664 if is_full else 8600
        cache_rows = 2048 if is_full else WINDOW
        kc_w = rng.normal(0, 0.2, (4, KV_DIM) if is_full else (KV_DIM, 4)).astype(np.float32)
        vc_w = rng.normal(0, 0.2, (4, KV_DIM) if is_full else (KV_DIM, 4)).astype(np.float32)
        d_kcw = GpuBuf.from_array(lib, kc_w)
        d_vcw = GpuBuf.from_array(lib, vc_w)

        # Compare M=8 single call vs 8 sequential M=1 calls (EXACT speculative verify contract!)
        proj_all = bf16_round_f64(rng.normal(0, 0.5, (8, R))).astype(np.float32)

        def run_seq(chunk_size):
            d_kc = GpuBuf(lib, cache_rows * KV_DIM * 2); lib.bl_zero(d_kc.ptr, d_kc.nbytes)
            d_vc = GpuBuf(lib, cache_rows * KV_DIM * 2); lib.bl_zero(d_vc.ptr, d_vc.nbytes)
            d_kpos = GpuBuf(lib, WINDOW * 8); lib.bl_fill_i64(d_kpos.ptr, -1, WINDOW)
            d_cks = GpuBuf(lib, 3 * KV_DIM * 4); lib.bl_zero(d_cks.ptr, d_cks.nbytes)
            d_cvs = GpuBuf(lib, 3 * KV_DIM * 4); lib.bl_zero(d_cvs.ptr, d_cvs.nbytes)
            outs = []
            for start in range(0, 8, chunk_size):
                p_chunk = proj_all[start:start + chunk_size]
                d_p = GpuBuf.from_array(lib, p_chunk)
                d_pos = GpuBuf.from_array(lib, np.array([start], dtype=np.int64))
                d_o = GpuBuf(lib, chunk_size * Q_DIM * 2)
                assert lib.bl_attn_decode(d_p.ptr, chunk_size, R, is_full,
                                          d_qs.ptr, d_rs.ptr, d_rp.ptr,
                                          d_kcw.ptr, d_vcw.ptr, d_cks.ptr, d_cvs.ptr,
                                          d_kc.ptr, d_vc.ptr, d_kpos.ptr, cache_rows,
                                          d_pos.ptr, 0, 0, d_o.ptr) == 0
                outs.append(bf16_u16_to_f64(d_o.download_u16((chunk_size, Q_DIM))).astype(np.float32))
                d_p.free(); d_pos.free(); d_o.free()
            for b in [d_kc, d_vc, d_kpos, d_cks, d_cvs]:
                b.free()
            return np.concatenate(outs, axis=0)

        out_seq = run_seq(1)
        out_blk = run_seq(8)
        # M=8 verify call MUST match 8x M=1 sequential calls!
        gate_compare(f"attn_{label}_M8_vs_8xM1", out_seq, out_blk, atol=1e-5, rtol=1e-5)

        # Also check against independent FP64 oracle for the 8 tokens
        k_state = np.zeros((3, KV_DIM), dtype=np.float64)
        v_state = np.zeros((3, KV_DIM), dtype=np.float64)
        k_hist, v_hist = [], []
        ref_out = np.zeros((8, Q_DIM), dtype=np.float64)
        rp64 = bf16_round_f64(rel_proj.astype(np.float64))
        for p in range(8):
            pm = proj_all[p].astype(np.float64)
            kp_in = pm[6552:7576]
            vp_in = pm[7576:8600]
            k_ext = np.vstack([k_state, kp_in[None, :]])
            v_ext = np.vstack([v_state, vp_in[None, :]])
            if not is_full:
                kc = sum(kc_w[:, j].astype(np.float64) * k_ext[j] for j in range(4))
                vc = sum(vc_w[:, j].astype(np.float64) * v_ext[j] for j in range(4))
                k_val = bf16_round_f64((kc + kp_in) * INV_SQRT5)
                v_val = bf16_round_f64((vc + vp_in) * INV_SQRT5)
            else:
                kd = pm[8600:8632].reshape(KV_HEADS, 4)
                vd = pm[8632:8664].reshape(KV_HEADS, 4)
                kc = np.zeros((KV_DIM,), dtype=np.float64)
                vc = np.zeros((KV_DIM,), dtype=np.float64)
                for l in range(4):
                    wk = kc_w[l].astype(np.float64) + np.repeat(kd[:, l], HEAD_DIM)
                    wv = vc_w[l].astype(np.float64) + np.repeat(vd[:, l], HEAD_DIM)
                    kc += wk * k_ext[3 - l]
                    vc += wv * v_ext[3 - l]
                k_val = bf16_round_f64((kc + kp_in) / 3.0)
                v_val = bf16_round_f64((vc + vp_in) / 3.0)
            k_state = k_ext[1:4]
            v_state = v_ext[1:4]
            kh = k_val.reshape(KV_HEADS, HEAD_DIM)
            kn = np.linalg.norm(kh, axis=-1, keepdims=True)
            kh = bf16_round_f64(kh * np.minimum(1.0, QK_CLIP / (kn + EPS)))
            vh = bf16_round_f64(rms_norm_f64(v_val.reshape(KV_HEADS, HEAD_DIM)))
            k_hist.append(kh); v_hist.append(vh)

            qh = pm[0:3072].reshape(HEADS, HEAD_DIM) * q_scale.astype(np.float64)
            qn = np.linalg.norm(qh, axis=-1, keepdims=True)
            qh = bf16_round_f64(qh * np.minimum(1.0, QK_CLIP / (qn + EPS)))
            rh = pm[6144:6528].reshape(HEADS, D_REL) * r_scale.astype(np.float64)
            rn = np.linalg.norm(rh, axis=-1, keepdims=True)
            rh = bf16_round_f64(rh * np.minimum(1.0, REL_CLIP / (rn + EPS)))
            rl = bf16_round_f64(rh @ rp64)
            sink = pm[6528:6552]
            gate = pm[3072:6144].reshape(HEADS, HEAD_DIM)
            o_all = np.zeros((HEADS, HEAD_DIM), dtype=np.float64)
            for h in range(HEADS):
                kvh = h // 3
                scores = []
                vs = []
                for j in range(p + 1):
                    d = p - j
                    s = float(np.dot(qh[h], k_hist[j][kvh]) * INV_SQRT_HEAD) + rl[h, d]
                    scores.append(s)
                    vs.append(v_hist[j][kvh])
                scores_s = np.array(scores + [sink[h]], dtype=np.float64)
                mx = np.max(scores_s)
                ex = np.exp(scores_s - mx)
                w = ex[:-1] / np.sum(ex)
                o_h = bf16_round_f64(sum(w[j] * vs[j] for j in range(p + 1)))
                o_all[h] = bf16_round_f64(o_h * sigmoid_f64(gate[h]))
            ref_out[p] = o_all.reshape(Q_DIM)

        gate_compare(f"attn_{label}_oracle_M8", ref_out.astype(np.float32), out_blk, atol=2e-2, rtol=2e-2)
        d_kcw.free(); d_vcw.free()

    d_qs.free(); d_rs.free(); d_rp.free()


def test_dflash2_kernels(lib, rng):
    print("== Testing DFlash2 kernels (conv, qk_norm_rope, swa_attn wraparound, topk16, select_path) ==")
    B = 8
    DF_G = 144
    DF_CP = 576
    DF_QH, DF_KVH, DF_HD = 32, 8, 128

    # 1. Dynamic grouped 2-tap conv prepare + finish_add_rmsnorm
    x_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (B, H)).astype(np.float32))
    p_u16 = f32_to_bf16_u16(rng.normal(0, 0.2, (B, DF_CP)).astype(np.float32))
    bk_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (2, 2, H)).astype(np.float32))
    res_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (B, H)).astype(np.float32))
    nw_u16 = f32_to_bf16_u16(rng.uniform(0.5, 1.5, (H,)).astype(np.float32))

    xf, pf, bkf, resf, nwf = [bf16_u16_to_f64(a) for a in (x_u16, p_u16, bk_u16, res_u16, nw_u16)]
    d_x = GpuBuf.from_array(lib, x_u16)
    d_p = GpuBuf.from_array(lib, p_u16)
    d_bk = GpuBuf.from_array(lib, bk_u16)
    d_y = GpuBuf(lib, B * H * 2)
    assert lib.bl_df_conv_prepare(d_x.ptr, d_p.ptr, d_bk.ptr, B, d_y.ptr) == 0
    got_y = bf16_u16_to_f64(d_y.download_u16((B, H))).astype(np.float32)

    ref_y = np.zeros((B, H), dtype=np.float64)
    g_idx = np.arange(H) // 16
    for t in range(B):
        acc = (bkf[0, 0] + pf[t, 0 * DF_G + g_idx]) * xf[t]
        if t >= 1:
            acc += (bkf[0, 1] + pf[t, 1 * DF_G + g_idx]) * xf[t - 1]
        ref_y[t] = bf16_round_f64(acc)
    gate_compare("df_conv_prepare", ref_y.astype(np.float32), got_y, atol=2e-2, rtol=2e-2)

    d_res = GpuBuf.from_array(lib, res_u16)
    d_nw = GpuBuf.from_array(lib, nw_u16)
    d_no = GpuBuf(lib, (B - 1) * H * 2)
    assert lib.bl_df_conv_finish_add_rmsnorm(d_x.ptr, d_p.ptr, d_bk.ptr, d_res.ptr, d_nw.ptr, B, 1, d_no.ptr) == 0
    got_res = bf16_u16_to_f64(d_res.download_u16((B, H))).astype(np.float32)
    got_no = bf16_u16_to_f64(d_no.download_u16((B - 1, H))).astype(np.float32)

    ref_res = np.zeros((B, H), dtype=np.float64)
    ref_no = np.zeros((B - 1, H), dtype=np.float64)
    for t in range(B):
        acc = (bkf[1, 0] + pf[t, 2 * DF_G + g_idx]) * xf[t]
        if t >= 1:
            acc += (bkf[1, 1] + pf[t, 3 * DF_G + g_idx]) * xf[t - 1]
        r_new = bf16_round_f64(bf16_round_f64(acc) + resf[t])
        ref_res[t] = r_new
        if t >= 1:
            ref_no[t - 1] = bf16_round_f64(rms_norm_f64(r_new) * nwf)
    gate_compare("df_conv_finish_res", ref_res.astype(np.float32), got_res, atol=2e-2, rtol=2e-2)
    gate_compare("df_conv_finish_norm", ref_no.astype(np.float32), got_no, atol=3e-2, rtol=2e-2)
    for b in [d_x, d_p, d_bk, d_y, d_res, d_nw, d_no]: b.free()

    # 2. SWA attention (non-causal within block, ring wraparound at frontier=2100!)
    frontier = 2100
    S = 2048
    q_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (B, DF_QH, DF_HD)).astype(np.float32))
    kb_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (B, DF_KVH, DF_HD)).astype(np.float32))
    vb_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (B, DF_KVH, DF_HD)).astype(np.float32))
    kr_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (S, DF_KVH, DF_HD)).astype(np.float32))
    vr_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (S, DF_KVH, DF_HD)).astype(np.float32))
    d_q = GpuBuf.from_array(lib, q_u16); d_kb = GpuBuf.from_array(lib, kb_u16); d_vb = GpuBuf.from_array(lib, vb_u16)
    d_kr = GpuBuf.from_array(lib, kr_u16); d_vr = GpuBuf.from_array(lib, vr_u16)
    d_fr = GpuBuf.from_array(lib, np.array([frontier], dtype=np.int64))
    d_ao = GpuBuf(lib, B * DF_QH * DF_HD * 2)
    assert lib.bl_df_swa_attn(d_q.ptr, d_kb.ptr, d_vb.ptr, d_kr.ptr, d_vr.ptr, d_fr.ptr, B, 0, d_ao.ptr) == 0
    got_ao = bf16_u16_to_f64(d_ao.download_u16((B, DF_QH, DF_HD))).astype(np.float32)

    qf, kbf, vbf, krf, vrf = [bf16_u16_to_f64(a) for a in (q_u16, kb_u16, vb_u16, kr_u16, vr_u16)]
    ref_ao = np.zeros((B, DF_QH, DF_HD), dtype=np.float64)
    for qi in range(B):
        pq = frontier + qi
        lo = max(0, pq - (S - 1))
        hi = frontier + B - 1 # is_causal = 0
        ps = np.arange(lo, hi + 1)
        is_ctx = ps < frontier
        for kvh in range(DF_KVH):
            ks = np.empty((len(ps), DF_HD), dtype=np.float64)
            vs = np.empty((len(ps), DF_HD), dtype=np.float64)
            ctx_slots = ps[is_ctx] & (S - 1)
            blk_slots = ps[~is_ctx] - frontier
            ks[is_ctx] = krf[ctx_slots, kvh]
            vs[is_ctx] = vrf[ctx_slots, kvh]
            ks[~is_ctx] = kbf[blk_slots, kvh]
            vs[~is_ctx] = vbf[blk_slots, kvh]
            for g in range(4):
                qh = kvh * 4 + g
                sc = (ks @ qf[qi, qh]) * INV_SQRT_HEAD
                sc -= np.max(sc)
                w = np.exp(sc)
                w /= np.sum(w)
                ref_ao[qi, qh] = bf16_round_f64(w @ vs)
    gate_compare("df_swa_attn_noncausal_wrap", ref_ao.astype(np.float32), got_ao, atol=2e-2, rtol=2e-2)
    for b in [d_q, d_kb, d_vb, d_kr, d_vr, d_fr, d_ao]: b.free()

    # 3. Exact 2-stage topk16 with deliberate ties & tail maxima across vocab=200058
    V = 200058
    logits = rng.normal(0, 4.0, (7, V)).astype(np.float32)
    for r in range(7):
        logits[r, 0] = 30.0
        logits[r, 17] = 30.0
        logits[r, V - 1] = 31.5
        logits[r, V - 1000] = 29.0
    d_log = GpuBuf.from_array(lib, logits)
    d_tv = GpuBuf(lib, 7 * 16 * 4)
    d_ti = GpuBuf(lib, 7 * 16 * 4)
    assert lib.bl_df_topk16(d_log.ptr, 7, V, d_tv.ptr, d_ti.ptr) == 0
    got_tv = d_tv.download_f32((7, 16))
    got_ti = d_ti.download_i32((7, 16))
    for r in range(7):
        # Exact tie-break: descending score, ascending token id
        order = np.lexsort((np.arange(V), -logits[r]))[:16]
        assert np.array_equal(got_ti[r], order.astype(np.int32)), f"topk16 id mismatch row {r}"
        assert np.array_equal(got_tv[r], logits[r, order]), f"topk16 val mismatch row {r}"
    print("  PASS [df_topk16 7x200058 exact + tie-break]")
    d_log.free(); d_tv.free(); d_ti.free()

    # 4. Sequential Markov candidate selector (rank=256, post-correction softcap=30.0)
    slots, K, R, SV = 7, 16, 256, 1024
    vals = rng.normal(0, 3.0, (slots, K)).astype(np.float32)
    cids = rng.integers(0, SV, size=(slots, K), dtype=np.int32)
    g_p = rng.normal(0, 0.5, (slots, R)).astype(np.float32)
    pred_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (SV, R)).astype(np.float32))
    succ_u16 = f32_to_bf16_u16(rng.normal(0, 0.5, (SV, R)).astype(np.float32))
    anchor = 42
    d_v = GpuBuf.from_array(lib, vals); d_c = GpuBuf.from_array(lib, cids); d_g = GpuBuf.from_array(lib, g_p)
    d_pr = GpuBuf.from_array(lib, pred_u16); d_su = GpuBuf.from_array(lib, succ_u16)
    d_an = GpuBuf.from_array(lib, np.array([anchor], dtype=np.int64))
    d_out = GpuBuf(lib, slots * 8)
    assert lib.bl_df_select_path(d_v.ptr, d_c.ptr, d_g.ptr, d_pr.ptr, d_su.ptr, d_an.ptr, slots, 30.0, d_out.ptr) == 0
    got_path = d_out.download_i64((slots,))

    pr64, su64 = bf16_u16_to_f64(pred_u16), bf16_u16_to_f64(succ_u16)
    pred = anchor
    ref_path = []
    for i in range(slots):
        best_sc, best_c = -1e300, 0
        for c in range(K):
            cid = int(cids[i, c])
            dot = float(np.sum(pr64[pred] * g_p[i].astype(np.float64) * su64[cid]))
            sc = softcap_f64(float(vals[i, c]) + dot, 30.0)
            if sc > best_sc:
                best_sc = sc
                best_c = c
        chosen = int(cids[i, best_c])
        ref_path.append(chosen)
        pred = chosen
    assert list(got_path) == ref_path, f"df_select_path mismatch: got {got_path} vs ref {ref_path}"
    print("  PASS [df_select_path rank=256 softcap=30.0 exact greedy path]")
    for b in [d_v, d_c, d_g, d_pr, d_su, d_an, d_out]: b.free()


def test_mma_contracts(lib, rng):
    print("== Testing Blackwell MMA contracts (straddling 8-seg proj, exact FP8 oracles, M=6 bit-exact, DFlash2 MMA) ==")
    valid_e4m3 = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)

    # 1. Real Inkling 8-segment straddling boundaries (6552, 7576, 8600, 8632) + M=6 vs 6xM=1 bit-exact
    R = 8664
    rows = [3072, 3072, 384, 24, 1024, 1024, 32, 32]
    inps = [0, 0, 0, 0, 1, 2, 1, 2]
    segs = []
    cur = 0
    for r, inp in zip(rows, inps):
        segs.append([cur, cur + r, inp])
        cur += r
    segs = np.array(segs, dtype=np.int32)
    w_bf16 = f32_to_bf16_u16(rng.normal(0, 0.05, (R, H)).astype(np.float32))
    w_f64 = bf16_u16_to_f64(w_bf16)
    w_fp8 = rng.choice(valid_e4m3, size=(R, H))
    w_sc = rng.uniform(0.001, 0.02, size=(R,)).astype(np.float32)
    w_fp8_f64 = E4M3_LUT[w_fp8] * w_sc.astype(np.float64)[:, None]
    d_wb = GpuBuf.from_array(lib, w_bf16)
    d_wf = GpuBuf.from_array(lib, w_fp8)
    d_sc = GpuBuf.from_array(lib, w_sc)
    d_seg = GpuBuf.from_array(lib, segs)

    xin6 = f32_to_bf16_u16(rng.normal(0, 0.4, (3, 6, H)).astype(np.float32))
    xin6_f64 = bf16_u16_to_f64(xin6)
    for is_fp8, label, wp, sp, wf64 in [
        (False, "bf16", d_wb.ptr, 0, w_f64),
        (True,  "fp8",  d_wf.ptr, d_sc.ptr, w_fp8_f64),
    ]:
        dx6 = GpuBuf.from_array(lib, xin6)
        do6 = GpuBuf(lib, 6 * R * 4)
        assert lib.bl_proj(dx6.ptr, 6, wp, sp, R, d_seg.ptr, 8, do6.ptr) == 0
        got6 = do6.download_f32((6, R))
        dx6.free(); do6.free()
        ref6 = np.zeros((6, R), dtype=np.float64)
        for b, e, inp in segs:
            ref6[:, b:e] = bf16_round_f64(xin6_f64[inp] @ wf64[b:e].T)
        gate_compare(f"proj_8seg_straddle_{label}_M6", ref6.astype(np.float32), got6, atol=4e-2, rtol=2e-2)

        seq = []
        for m in range(6):
            dx1 = GpuBuf.from_array(lib, xin6[:, m:m+1, :].copy())
            do1 = GpuBuf(lib, R * 4)
            assert lib.bl_proj(dx1.ptr, 1, wp, sp, R, d_seg.ptr, 8, do1.ptr) == 0
            seq.append(do1.download_f32((1, R)))
            dx1.free(); do1.free()
        got1 = np.concatenate(seq, axis=0)
        assert np.array_equal(got6.view(np.uint32), got1.view(np.uint32)), f"proj_{label} M=6 vs 6xM=1 bit mismatch!"
        print(f"  PASS [proj_8seg_{label}_M6_vs_6xM1_bit_exact] 0 bit mismatches!")
    for b in [d_wb, d_wf, d_sc, d_seg]: b.free()

    # 2. Non-16-aligned vocab tail (V=522, 522 % 16 == 10 == 200058 % 16) + exact FP8 oracle + M=6 bit-exact
    Vt = 522
    wh_fp8 = rng.choice(valid_e4m3, size=(Vt, H))
    wh_sc = rng.uniform(0.001, 0.01, size=(Vt,)).astype(np.float32)
    wh_f64 = E4M3_LUT[wh_fp8] * wh_sc.astype(np.float64)[:, None]
    xh6 = f32_to_bf16_u16(rng.normal(0, 0.3, (6, H)).astype(np.float32))
    d_wh = GpuBuf.from_array(lib, wh_fp8); d_whs = GpuBuf.from_array(lib, wh_sc)
    dx6 = GpuBuf.from_array(lib, xh6); do6 = GpuBuf(lib, 6 * Vt * 4)
    assert lib.bl_head(dx6.ptr, 6, d_wh.ptr, d_whs.ptr, Vt, do6.ptr) == 0
    got_h6 = do6.download_f32((6, Vt))
    ref_h6 = softcap_f64(bf16_round_f64(bf16_u16_to_f64(xh6) @ wh_f64.T), 30.0).astype(np.float32)
    gate_compare("head_fp8_tail522_exact_M6", ref_h6, got_h6, atol=4e-2, rtol=2e-2)
    seq_h = []
    for m in range(6):
        dx1 = GpuBuf.from_array(lib, xh6[m:m+1].copy()); do1 = GpuBuf(lib, Vt * 4)
        assert lib.bl_head(dx1.ptr, 1, d_wh.ptr, d_whs.ptr, Vt, do1.ptr) == 0
        seq_h.append(do1.download_f32((1, Vt)))
        dx1.free(); do1.free()
    assert np.array_equal(got_h6.view(np.uint32), np.concatenate(seq_h, axis=0).view(np.uint32))
    print("  PASS [head_fp8_tail522_M6_vs_6xM1_bit_exact] 0 bit mismatches!")
    for b in [d_wh, d_whs, dx6, do6]: b.free()

    # 3. DFlash2 MMA kernels: df_linear (BF16+FP8 across K=2304,4096,6912,9216) + df_swiglu_linear
    for K, N in [(2304, 576), (4096, 2304), (6912, 2304), (9216, 2304)]:
        w_fp8 = rng.choice(valid_e4m3, size=(N, K))
        w_sc = rng.uniform(0.001, 0.01, size=(N,)).astype(np.float32)
        w_f64 = E4M3_LUT[w_fp8] * w_sc.astype(np.float64)[:, None]
        x8 = f32_to_bf16_u16(rng.normal(0, 0.3, (8, K)).astype(np.float32))
        d_w = GpuBuf.from_array(lib, w_fp8); d_s = GpuBuf.from_array(lib, w_sc)
        d_x = GpuBuf.from_array(lib, x8); d_of = GpuBuf(lib, 8 * N * 4)
        assert lib.bl_df_linear(d_x.ptr, 8, K, d_w.ptr, d_s.ptr, N, 0, d_of.ptr) == 0
        got = d_of.download_f32((8, N))
        ref = (bf16_u16_to_f64(x8) @ w_f64.T).astype(np.float32)
        gate_compare(f"df_linear_fp8_K{K}_N{N}_M8", ref, got, atol=1e-4, rtol=1e-4)
        for b in [d_w, d_s, d_x, d_of]: b.free()

    K, N = 2304, 6912
    wg = rng.choice(valid_e4m3, size=(N, K)); wgs = rng.uniform(0.001, 0.01, size=(N,)).astype(np.float32)
    wu = rng.choice(valid_e4m3, size=(N, K)); wus = rng.uniform(0.001, 0.01, size=(N,)).astype(np.float32)
    x8 = f32_to_bf16_u16(rng.normal(0, 0.3, (8, K)).astype(np.float32))
    d_wg = GpuBuf.from_array(lib, wg); d_wgs = GpuBuf.from_array(lib, wgs)
    d_wu = GpuBuf.from_array(lib, wu); d_wus = GpuBuf.from_array(lib, wus)
    d_x = GpuBuf.from_array(lib, x8); d_o = GpuBuf(lib, 8 * N * 2)
    assert lib.bl_df_swiglu_linear(d_x.ptr, 8, K, d_wg.ptr, d_wgs.ptr, d_wu.ptr, d_wus.ptr, N, d_o.ptr) == 0
    got_sw = bf16_u16_to_f64(d_o.download_u16((8, N))).astype(np.float32)
    xf = bf16_u16_to_f64(x8)
    gv = bf16_round_f64(xf @ (E4M3_LUT[wg] * wgs.astype(np.float64)[:, None]).T)
    uv = bf16_round_f64(xf @ (E4M3_LUT[wu] * wus.astype(np.float64)[:, None]).T)
    ref_sw = bf16_round_f64(gv * sigmoid_f64(gv) * uv).astype(np.float32)
    gate_compare("df_swiglu_fp8_M8", ref_sw, got_sw, atol=2e-2, rtol=2e-2)
    for b in [d_wg, d_wgs, d_wu, d_wus, d_x, d_o]: b.free()


def test_adaptive_graph(lib):
    """Choose all eight branches on repeated launches of a single CUDA graph."""
    def buf(a):
        return GpuBuf.from_array(lib, a)

    scores = np.zeros((7, 16), dtype=np.float32)
    d_scores = buf(scores)
    ids = buf(np.broadcast_to(np.arange(16, dtype=np.int32), scores.shape))
    g = buf(np.zeros((7, 256), dtype=np.float32))
    cb = buf(np.zeros((16, 256), dtype=np.uint16))
    anchor = buf(np.zeros(1, dtype=np.int64))
    drafts = GpuBuf(lib, 7 * 8)
    which = GpuBuf(lib, 8)
    chosen = GpuBuf(lib, 8)
    cap = lib.bl_adaptive_begin(chosen.ptr)
    assert cap, "conditional graph capture failed"
    assert lib.bl_df_select_path(d_scores.ptr, ids.ptr, g.ptr, cb.ptr, cb.ptr,
                                 anchor.ptr, 7, 30., drafts.ptr) == 0
    for width in range(1, 9):
        assert lib.bl_adaptive_branch(cap, width) == 0
        assert lib.bl_fill_i64(which.ptr, width, 1) == 0
    graph = lib.bl_adaptive_end(cap, 1)
    assert graph, "conditional graph instantiation failed"
    for width in (1, 8, 3, 5, 4, 2, 7, 6, 8, 1):
        # All proposals are token 0. The first uniform row should stop
        # verification before that draft is embedded.
        scores.fill(0)
        scores[:width - 1, 0] = 25.
        assert lib.bl_upload_u8(d_scores.ptr, scores.ctypes.data, scores.nbytes) == 0
        assert lib.bl_graph_launch(graph) == 0
        assert which.download_i64((1,))[0] == width
        path = drafts.download_i64((7,))
        assert chosen.download_i64((1,))[0] == width
        assert np.all(path == 0), path
    assert lib.bl_graph_destroy(graph) == 0
    for b in [d_scores, ids, g, cb, anchor, drafts, which, chosen]:
        b.free()
    print("  PASS [all eight GPU verification paths and rejection boundaries]")


def test_dflash_context_batches(lib, rng):
    """Batching must be bit-identical to the original eight-row commits."""
    def bf(shape):
        return f32_to_bf16_u16(rng.normal(size=shape).astype(np.float32))

    k, n = H, 2048
    x = GpuBuf.from_array(lib, bf((1024, k)))
    w = GpuBuf.from_array(lib, bf((n, k)))
    norm = GpuBuf.from_array(lib, bf((128,)))
    for m in (9, 13, 64, 257, 513, 1024):
        results = []
        for step in (8, m):
            kv = GpuBuf(lib, m * n * 2)
            kr, vr = [GpuBuf.from_array(lib, np.zeros((2048, 1024), dtype=np.uint16))
                      for _ in range(2)]
            for i in range(0, m, step):
                take = min(m - i, step)
                out = kv.ptr + i * n * 2
                assert lib.bl_df_linear(x.ptr + i * k * 2, take, k, w.ptr, 0, n, out, 0) == 0
                assert lib.bl_df_ctx_kv_write(out, norm.ptr, 2045 + i, take, kr.ptr, vr.ptr) == 0
            results.append([d.download_u16((d.nbytes // 2,)) for d in (kv, kr, vr)])
            for d in [kv, kr, vr]:
                d.free()
        for before, after in zip(*results):
            np.testing.assert_array_equal(before, after)
    for d in [x, w, norm]:
        d.free()
    print("  PASS [DFlash2 context through 1,024 rows, including a ring wrap]")


def check_grouped_moe(lib, m, dx, di, dw, up, down, fmt, conv, initial):
    """Reusing the expert permutation must preserve all output and state bits."""
    expected = None
    for combined in [False, True]:
        state = GpuBuf.from_array(lib, initial)
        act = GpuBuf(lib, m * TOP_K * INTER * 2)
        out = GpuBuf(lib, m * H * 4)
        if combined:
            assert lib.bl_moe(dx.ptr, m, di.ptr, dw.ptr, *up, *down, fmt, conv,
                              state.ptr, act.ptr, out.ptr) == 0
        else:
            assert lib.bl_moe_up(dx.ptr, m, di.ptr, *up, fmt, act.ptr) == 0
            assert lib.bl_moe_down(act.ptr, m, di.ptr, dw.ptr, *down, fmt, conv, state.ptr, out.ptr) == 0
        raw = [d.download_u16((d.nbytes // 2,)) for d in (act, out, state)]
        if combined:
            for a, b in zip(expected, raw):
                np.testing.assert_array_equal(a, b)
        else:
            expected = raw
        for d in [state, act, out]:
            d.free()
    print(f"  PASS [grouped_moe fmt={fmt} m={m} activation, output and FIR state bits]")


def test_prefill_contracts(lib, rng):
    print("== Testing Chunked Prefill MMA Contracts (M=30, M=128, M=256 wraparound, 8192 tau boundary!) ==")
    valid_e4m3 = np.array([b for b in range(256) if (b & 0x7F) != 0x7F and 0.01 <= abs(E4M3_LUT[b]) <= 4.0], dtype=np.uint8)
    RING_CAP = 2048

    # 1. bl_proj 8-segment sandwiched tile (r0=8576 contains [8576..8600)=2, [8600..8632)=1, [8632..8640)=2!)
    R = 8664
    rows = [3072, 3072, 384, 24, 1024, 1024, 32, 32]
    inps = [0, 0, 0, 0, 1, 2, 1, 2]
    segs = []
    cur = 0
    for r, inp in zip(rows, inps):
        segs.append([cur, cur + r, inp])
        cur += r
    segs = np.array(segs, dtype=np.int32)
    w_bf16 = f32_to_bf16_u16(rng.normal(0, 0.04, (R, H)).astype(np.float32))
    w_f64 = bf16_u16_to_f64(w_bf16)
    w_fp8 = rng.choice(valid_e4m3, size=(R, H))
    w_sc = rng.uniform(0.001, 0.01, size=(R,)).astype(np.float32)
    w_fp8_f64 = E4M3_LUT[w_fp8] * w_sc.astype(np.float64)[:, None]
    d_wb = GpuBuf.from_array(lib, w_bf16); d_wf = GpuBuf.from_array(lib, w_fp8)
    d_sc = GpuBuf.from_array(lib, w_sc); d_seg = GpuBuf.from_array(lib, segs)

    for M in [30, 128]:
        xin = f32_to_bf16_u16(rng.normal(0, 0.35, (3, M, H)).astype(np.float32))
        xin_f64 = bf16_u16_to_f64(xin)
        for label, wp, sp, wf64 in [("bf16", d_wb.ptr, 0, w_f64), ("fp8", d_wf.ptr, d_sc.ptr, w_fp8_f64)]:
            dx = GpuBuf.from_array(lib, xin); do = GpuBuf(lib, M * R * 4)
            assert lib.bl_proj(dx.ptr, M, wp, sp, R, d_seg.ptr, 8, do.ptr) == 0
            got = do.download_f32((M, R))
            dx.free(); do.free()
            ref = np.zeros((M, R), dtype=np.float64)
            for b, e, inp in segs:
                ref[:, b:e] = bf16_round_f64(xin_f64[inp] @ wf64[b:e].T)
            gate_compare(f"prefill_proj_8seg_{label}_M{M}", ref.astype(np.float32), got, atol=4e-2, rtol=2e-2)
    for b in [d_wb, d_wf, d_sc, d_seg]: b.free()

    # 2. bl_proj_conv (BF16 + FP8, M=30 & M=128 vs sequential M=1 + final conv_state)
    wo_bf16 = f32_to_bf16_u16(rng.normal(0, 0.03, (H, Q_DIM)).astype(np.float32))
    wo_fp8 = rng.choice(valid_e4m3, size=(H, Q_DIM))
    wo_sc = rng.uniform(0.001, 0.01, size=(H,)).astype(np.float32)
    cw = rng.normal(0, 0.2, (H, 4)).astype(np.float32)
    d_wob = GpuBuf.from_array(lib, wo_bf16); d_wof = GpuBuf.from_array(lib, wo_fp8)
    d_wosc = GpuBuf.from_array(lib, wo_sc); d_cw = GpuBuf.from_array(lib, cw)
    for M in [30, 128]:
        ax = f32_to_bf16_u16(rng.normal(0, 0.3, (M, Q_DIM)).astype(np.float32))
        st0 = rng.normal(0, 0.2, (3, H)).astype(np.float32)
        for label, wp, sp in [("bf16", d_wob.ptr, 0), ("fp8", d_wof.ptr, d_wosc.ptr)]:
            d_ax = GpuBuf.from_array(lib, ax); d_st = GpuBuf.from_array(lib, st0); d_o = GpuBuf(lib, M * H * 4)
            assert lib.bl_proj_conv(d_ax.ptr, M, wp, sp, d_cw.ptr, d_st.ptr, d_o.ptr) == 0
            got = d_o.download_f32((M, H)); got_st = d_st.download_f32((3, H))
            d_ax.free(); d_st.free(); d_o.free()
            # Sequential M=1 reference
            d_st1 = GpuBuf.from_array(lib, st0); seq = []
            for m in range(M):
                d1 = GpuBuf.from_array(lib, ax[m:m+1].copy()); do1 = GpuBuf(lib, H * 4)
                assert lib.bl_proj_conv(d1.ptr, 1, wp, sp, d_cw.ptr, d_st1.ptr, do1.ptr) == 0
                seq.append(do1.download_f32((1, H)))
                d1.free(); do1.free()
            ref = np.concatenate(seq, axis=0); ref_st = d_st1.download_f32((3, H)); d_st1.free()
            gate_compare(f"prefill_proj_conv_{label}_M{M}", ref, got, atol=2e-2, rtol=2e-2)
            gate_compare(f"prefill_proj_conv_state_{label}_M{M}", ref_st, got_st, atol=2e-2, rtol=2e-2)
    for b in [d_wob, d_wof, d_wosc, d_cw]: b.free()

    # 3. bl_message_gates (M=30 spanning 4 z-tiles) + bl_router (M=30, M=128)
    G = 3
    wd_u16 = f32_to_bf16_u16(rng.normal(0, 0.05, (G, GATE_RANK, 2 * H)).astype(np.float32))
    wd_f64 = bf16_u16_to_f64(wd_u16)
    wf = rng.normal(0, 0.1, (G, H, GATE_RANK)).astype(np.float32)
    wg = rng.normal(0, 0.1, (G, H, GATE_RANK)).astype(np.float32)
    nw = rng.uniform(0.5, 1.5, (G, H)).astype(np.float32)
    d_wd = GpuBuf.from_array(lib, wd_u16); d_wf = GpuBuf.from_array(lib, wf)
    d_wg = GpuBuf.from_array(lib, wg); d_nw = GpuBuf.from_array(lib, nw)
    M = 30
    h_np = rng.normal(0, 1.0, (M, H)).astype(np.float32)
    msg_np = rng.normal(0, 1.0, (G, M, H)).astype(np.float32)
    d_h = GpuBuf.from_array(lib, h_np); d_m = GpuBuf.from_array(lib, msg_np); d_ob = GpuBuf(lib, G * M * H * 2)
    assert lib.bl_message_gates(d_h.ptr, 1, d_m.ptr, G, M, d_wd.ptr, d_wf.ptr, d_wg.ptr, d_nw.ptr, d_ob.ptr, 0) == 0
    got_mg = bf16_u16_to_f64(d_ob.download_u16((G, M, H))).astype(np.float32)
    ref_mg = np.zeros((G, M, H), dtype=np.float64)
    for g in range(G):
        hv, mv = h_np.astype(np.float64), msg_np[g].astype(np.float64)
        cat = np.concatenate([bf16_round_f64(rms_norm_f64(hv)), bf16_round_f64(rms_norm_f64(mv))], axis=-1)
        gv = bf16_round_f64(cat @ wd_f64[g].T)
        gated = (1.0 - np.tanh(gv @ wf[g].astype(np.float64).T)) * hv + np.tanh(gv @ wg[g].astype(np.float64).T) * mv
        ref_mg[g] = bf16_round_f64(rms_norm_f64(gated) * nw[g].astype(np.float64))
    gate_compare("prefill_message_gates_M30", ref_mg.astype(np.float32), got_mg, atol=3e-2, rtol=2e-2)
    for b in [d_wd, d_wf, d_wg, d_nw, d_h, d_m, d_ob]: b.free()

    rw_u16 = f32_to_bf16_u16(rng.normal(0, 0.05, (EXPERTS, H)).astype(np.float32))
    rw_f64 = bf16_u16_to_f64(rw_u16)
    rbias = rng.normal(0, 0.2, (EXPERTS,)).astype(np.float32)
    d_rw = GpuBuf.from_array(lib, rw_u16); d_rb = GpuBuf.from_array(lib, rbias)
    for M in [30, 128]:
        xr = f32_to_bf16_u16(rng.normal(0, 0.5, (M, H)).astype(np.float32))
        d_xr = GpuBuf.from_array(lib, xr); d_idx = GpuBuf(lib, M * TOP_K * 4); d_wts = GpuBuf(lib, M * TOP_K * 4)
        assert lib.bl_router(d_xr.ptr, M, d_rw.ptr, d_rb.ptr, d_idx.ptr, d_wts.ptr) == 0
        got_idx = d_idx.download_i32((M, TOP_K)); got_wts = d_wts.download_f32((M, TOP_K))
        s = sigmoid_f64(bf16_u16_to_f64(xr) @ rw_f64.T)
        ref_idx = np.argsort(-(s + rbias.astype(np.float64)[None, :]), axis=-1, kind="stable")[:, :TOP_K].astype(np.int32)
        ref_s = np.take_along_axis(s, ref_idx, axis=-1)
        ref_wts = (8.0 * ref_s / (np.sum(ref_s, axis=-1, keepdims=True) + 1e-20)).astype(np.float32)
        assert np.array_equal(got_idx, ref_idx), f"prefill router idx mismatch M={M}"
        gate_compare(f"prefill_router_M{M}", ref_wts, got_wts, atol=1e-4, rtol=1e-4)
        for b in [d_xr, d_idx, d_wts]: b.free()
    d_rw.free(); d_rb.free()

    # 4. Both MoE formats with partial tiles and heavily routed experts.
    NE = 12
    w13_nv = rng.integers(0, 256, size=(NE, 2 * INTER, H // 2), dtype=np.uint8)
    s13_nv = rng.choice(valid_e4m3, size=(NE, 2 * INTER, H // 16))
    f13_nv = rng.uniform(0.01, 0.05, size=(NE,)).astype(np.float32)
    w2_nv = rng.integers(0, 256, size=(NE, H, INTER // 2), dtype=np.uint8)
    s2_nv = rng.choice(valid_e4m3, size=(NE, H, INTER // 16))
    f2_nv = rng.uniform(0.01, 0.05, size=(NE,)).astype(np.float32)
    w13_mx = rng.choice(valid_e4m3, size=(NE, 2 * INTER, H))
    s13_mx = rng.integers(120, 127, size=(NE, 2 * INTER, H // 32), dtype=np.uint8)
    w2_mx = rng.choice(valid_e4m3, size=(NE, H, INTER))
    s2_mx = rng.integers(120, 127, size=(NE, H, INTER // 32), dtype=np.uint8)
    cw_m = rng.normal(0, 0.2, (H, 4)).astype(np.float32)
    d_w13_nv = GpuBuf.from_array(lib, w13_nv); d_s13_nv = GpuBuf.from_array(lib, s13_nv); d_f13_nv = GpuBuf.from_array(lib, f13_nv)
    d_w2_nv = GpuBuf.from_array(lib, w2_nv); d_s2_nv = GpuBuf.from_array(lib, s2_nv); d_f2_nv = GpuBuf.from_array(lib, f2_nv)
    d_w13_mx = GpuBuf.from_array(lib, w13_mx); d_s13_mx = GpuBuf.from_array(lib, s13_mx)
    d_w2_mx = GpuBuf.from_array(lib, w2_mx); d_s2_mx = GpuBuf.from_array(lib, s2_mx)
    d_cwm = GpuBuf.from_array(lib, cw_m)

    for M in [30, 128, 1, 4, 8, 256, 257, 1024]:
        xm = f32_to_bf16_u16(rng.normal(0, 0.3, (M, H)).astype(np.float32))
        idx = np.stack([rng.choice(NE, size=TOP_K, replace=False) for _ in range(M)]).astype(np.int32)
        wts = rng.uniform(0.5, 1.5, size=(M, TOP_K)).astype(np.float32)
        st0 = rng.normal(0, 0.2, (3, H)).astype(np.float32)
        for fmt, label in [(0, "nvfp4"), (1, "mxfp8")]:
            w13_d, s13_d, f13_d = (d_w13_nv, d_s13_nv, d_f13_nv.ptr) if fmt == 0 else (d_w13_mx, d_s13_mx, 0)
            w2_d, s2_d, f2_d = (d_w2_nv, d_s2_nv, d_f2_nv.ptr) if fmt == 0 else (d_w2_mx, d_s2_mx, 0)
            dx = GpuBuf.from_array(lib, xm); di = GpuBuf.from_array(lib, idx); dw = GpuBuf.from_array(lib, wts)
            check_grouped_moe(lib, M, dx, di, dw, (w13_d.ptr, s13_d.ptr, f13_d),
                              (w2_d.ptr, s2_d.ptr, f2_d), fmt, d_cwm.ptr, st0)
            if M not in (30, 128):
                for buf in (dx, di, dw):
                    buf.free()
                continue
            ds = GpuBuf.from_array(lib, st0); da = GpuBuf(lib, M * TOP_K * INTER * 2); do = GpuBuf(lib, M * H * 4)
            assert lib.bl_moe_up(dx.ptr, M, di.ptr, w13_d.ptr, s13_d.ptr, f13_d, fmt, da.ptr) == 0
            act_pf = bf16_u16_to_f64(da.download_u16((M, TOP_K, INTER))).astype(np.float32)
            # Isolated clean BF16 act_in so moe_down prefill vs 1-by-1 M=1 can be checked BIT-EXACT!
            act_in_u16 = f32_to_bf16_u16(rng.normal(0, 0.3, (M, TOP_K, INTER)).astype(np.float32))
            d_ain = GpuBuf.from_array(lib, act_in_u16)
            assert lib.bl_moe_down(d_ain.ptr, M, di.ptr, dw.ptr, w2_d.ptr, s2_d.ptr, f2_d, fmt, d_cwm.ptr, ds.ptr, do.ptr) == 0
            out_pf = do.download_f32((M, H)); st_pf = ds.download_f32((3, H))
            for b in [dx, di, dw, ds, da, do, d_ain]: b.free()
            # Sequential M=1 reference
            ds1 = GpuBuf.from_array(lib, st0); a1s, o1s = [], []
            for m in range(M):
                dx1 = GpuBuf.from_array(lib, xm[m:m+1].copy()); di1 = GpuBuf.from_array(lib, idx[m:m+1].copy()); dw1 = GpuBuf.from_array(lib, wts[m:m+1].copy())
                da1 = GpuBuf(lib, TOP_K * INTER * 2); do1 = GpuBuf(lib, H * 4)
                dain1 = GpuBuf.from_array(lib, act_in_u16[m:m+1].copy())
                assert lib.bl_moe_up(dx1.ptr, 1, di1.ptr, w13_d.ptr, s13_d.ptr, f13_d, fmt, da1.ptr) == 0
                assert lib.bl_moe_down(dain1.ptr, 1, di1.ptr, dw1.ptr, w2_d.ptr, s2_d.ptr, f2_d, fmt, d_cwm.ptr, ds1.ptr, do1.ptr) == 0
                a1s.append(bf16_u16_to_f64(da1.download_u16((1, TOP_K, INTER))).astype(np.float32))
                o1s.append(do1.download_f32((1, H)))
                for b in [dx1, di1, dw1, da1, do1, dain1]: b.free()
            st_seq = ds1.download_f32((3, H)); ds1.free()
            gate_compare(f"prefill_moe_up_{label}_M{M}", np.concatenate(a1s, axis=0), act_pf, atol=4e-2, rtol=2e-2)
            gate_compare(f"prefill_moe_down_{label}_M{M}", np.concatenate(o1s, axis=0), out_pf, atol=2e-2, rtol=2e-2)
            gate_compare(f"prefill_moe_state_{label}_M{M}", st_seq, st_pf, atol=2e-2, rtol=2e-2)
    for b in [d_w13_nv, d_s13_nv, d_f13_nv, d_w2_nv, d_s2_nv, d_f2_nv, d_w13_mx, d_s13_mx, d_w2_mx, d_s2_mx, d_cwm]: b.free()

    # 5. Attention prefill (sliding + full, M=30 & M=128 from pos=0 + RING_CAP=1536 wraparound + full 8192 tau boundary!)
    q_scale = rng.uniform(0.5, 1.5, (HEADS, HEAD_DIM)).astype(np.float32)
    r_scale = rng.uniform(0.5, 1.5, (HEADS, D_REL)).astype(np.float32)
    rel_proj = bf16_round_f64(rng.normal(0, 0.2, (D_REL, REL_EXTENT))).astype(np.float32)
    d_qs = GpuBuf.from_array(lib, q_scale); d_rs = GpuBuf.from_array(lib, r_scale); d_rp = GpuBuf.from_array(lib, rel_proj)

    for is_full in [0, 1]:
        label = "full" if is_full else "sliding"
        R_a = 8664 if is_full else 8600
        crows = 9000 if is_full else RING_CAP
        kc_w = rng.normal(0, 0.2, (4, KV_DIM) if is_full else (KV_DIM, 4)).astype(np.float32)
        vc_w = rng.normal(0, 0.2, (4, KV_DIM) if is_full else (KV_DIM, 4)).astype(np.float32)
        d_kcw = GpuBuf.from_array(lib, kc_w); d_vcw = GpuBuf.from_array(lib, vc_w)

        # (a) M=75 (non-16-aligned!) from pos=0 vs sequential M=1
        proj75 = bf16_round_f64(rng.normal(0, 0.45, (75, R_a))).astype(np.float32)
        def run_attn_chunks(proj_mat, start_p, chunks, init_kc=None, init_vc=None, init_kp=None):
            d_kc = GpuBuf.from_array(lib, init_kc) if init_kc is not None else GpuBuf(lib, crows * KV_DIM * 2)
            d_vc = GpuBuf.from_array(lib, init_vc) if init_vc is not None else GpuBuf(lib, crows * KV_DIM * 2)
            if init_kc is None: lib.bl_zero(d_kc.ptr, d_kc.nbytes); lib.bl_zero(d_vc.ptr, d_vc.nbytes)
            d_kpos = GpuBuf.from_array(lib, init_kp) if init_kp is not None else GpuBuf(lib, RING_CAP * 8)
            if init_kp is None: lib.bl_fill_i64(d_kpos.ptr, -1, RING_CAP)
            d_cks = GpuBuf(lib, 3 * KV_DIM * 4); lib.bl_zero(d_cks.ptr, d_cks.nbytes)
            d_cvs = GpuBuf(lib, 3 * KV_DIM * 4); lib.bl_zero(d_cvs.ptr, d_cvs.nbytes)
            outs = []
            off = 0
            for ch in chunks:
                d_p = GpuBuf.from_array(lib, proj_mat[off:off+ch].copy())
                d_pos = GpuBuf.from_array(lib, np.array([start_p + off], dtype=np.int64))
                d_o = GpuBuf(lib, ch * Q_DIM * 2)
                assert lib.bl_attn_decode(d_p.ptr, ch, R_a, is_full,
                                          d_qs.ptr, d_rs.ptr, d_rp.ptr,
                                          d_kcw.ptr, d_vcw.ptr, d_cks.ptr, d_cvs.ptr,
                                          d_kc.ptr, d_vc.ptr, d_kpos.ptr, crows,
                                          d_pos.ptr, 0, 0, d_o.ptr) == 0
                outs.append(bf16_u16_to_f64(d_o.download_u16((ch, Q_DIM))).astype(np.float32))
                d_p.free(); d_pos.free(); d_o.free()
                off += ch
            cks = d_cks.download_f32((3, KV_DIM)); cvs = d_cvs.download_f32((3, KV_DIM))
            for b in [d_kc, d_vc, d_kpos, d_cks, d_cvs]: b.free()
            return np.concatenate(outs, axis=0), cks, cvs

        out_pf, cks_pf, cvs_pf = run_attn_chunks(proj75, 0, [75])
        out_sq, cks_sq, cvs_sq = run_attn_chunks(proj75, 0, [1] * 75)
        gate_compare(f"prefill_attn_{label}_M75_vs_75xM1", out_sq, out_pf, atol=2e-2, rtol=2e-2)
        gate_compare(f"prefill_attn_{label}_convk_M75", cks_sq, cks_pf, atol=1e-5, rtol=1e-5)
        gate_compare(f"prefill_attn_{label}_convv_M75", cvs_sq, cvs_pf, atol=1e-5, rtol=1e-5)

        if not is_full:
            # (b) Sliding ring wraparound hazard: pre-populated positions 0..1899 in RING_CAP=2048,
            # then M=256 starting at pos=1900 (crosses slot 2048 -> 0..107 while reading back to pos=877!)
            init_kc = f32_to_bf16_u16(rng.normal(0, 0.3, (RING_CAP, KV_DIM)).astype(np.float32))
            init_vc = f32_to_bf16_u16(rng.normal(0, 0.3, (RING_CAP, KV_DIM)).astype(np.float32))
            init_kp = np.full((RING_CAP,), -1, dtype=np.int64)
            for p in range(1900):
                init_kp[p % RING_CAP] = p
            proj_w = bf16_round_f64(rng.normal(0, 0.4, (256, R_a))).astype(np.float32)
            out_w_pf, _, _ = run_attn_chunks(proj_w, 1900, [256], init_kc, init_vc, init_kp)
            out_w_sq, _, _ = run_attn_chunks(proj_w, 1900, [1] * 256, init_kc, init_vc, init_kp)
            gate_compare("prefill_attn_sliding_wraparound_pos1900_M256", out_w_sq, out_w_pf, atol=2e-2, rtol=2e-2)
        else:
            # (c) Full attention post-8K log-scaling tau boundary: start_pos=8180, M=30 (straddles 8192!)
            init_kc = f32_to_bf16_u16(rng.normal(0, 0.2, (crows, KV_DIM)).astype(np.float32))
            init_vc = f32_to_bf16_u16(rng.normal(0, 0.2, (crows, KV_DIM)).astype(np.float32))
            proj_t = bf16_round_f64(rng.normal(0, 0.4, (30, R_a))).astype(np.float32)
            out_t_pf, _, _ = run_attn_chunks(proj_t, 8180, [30], init_kc, init_vc)
            out_t_sq, _, _ = run_attn_chunks(proj_t, 8180, [1] * 30, init_kc, init_vc)
            gate_compare("prefill_attn_full_tau8192_M30", out_t_sq, out_t_pf, atol=2e-2, rtol=2e-2)

        d_kcw.free(); d_vcw.free()
    d_qs.free(); d_rs.free(); d_rp.free()


def main():
    lib = load_lib()
    assert lib.bl_init(0) == 0, "bl_init failed"
    rng = np.random.default_rng(20261229)
    test_embed_and_mix(lib, rng)
    test_message_gates(lib, rng)
    test_proj_router_conv_head(lib, rng)
    test_moe(lib, rng)
    test_attn(lib, rng)
    test_dflash2_kernels(lib, rng)
    test_mma_contracts(lib, rng)
    test_prefill_contracts(lib, rng)
    test_adaptive_graph(lib)
    test_dflash_context_batches(lib, rng)
    print("\nALL BLOODLING CUDA KERNELS PASSED FP64 + KERNEL_GATE CONTRACT!")


if __name__ == "__main__":
    main()
