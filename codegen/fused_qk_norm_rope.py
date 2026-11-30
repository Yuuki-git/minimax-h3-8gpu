"""Fused NineToothed Q/K RMSNorm(128) + 3-Axis Indexed MRoPE(96/128) kernel.

Replaces 3 separate kernels per layer in MiniMaxH3Attention:
  1. `rmsnormKernel<1024u>` on Q (87.5% idle threads, writes 50 MB temp)
  2. `rmsnormKernel<1024u>` on K (87.5% idle threads, writes 50 MB temp)
  3. `mropeKernel` on Q & K (reads 100 MB, writes 100 MB)

With ONE NineToothed kernel (`ss5_v6_qk_norm_rope`) that:
- Reads strided `q_in`, `k_in` directly from `qkv_proj` (`[N, H, 128]`,
  `token_stride = 3 * H * 128` or contiguous).
- Gathers `cos_cache[pos, :]` and `sin_cache[pos, :]` using per-token
  `positions[tok]` (`int64[N]`, clamping out-of-range indices to 0 to match
  `mrope/cuda/kernel.cuh`), supporting both sequential `0..N-1` FL2VA runs
  and arbitrary reordered/duplicated `position_ids`.
- Tiles `head_dim = 128` into `8 × 16` exact power-of-2 chunks (`[0:48)` = chunks 0..2,
  `[48:96)` = chunks 3..5, `[96:128)` = chunks 6..7) across `BLOCK_T = 16` tokens
  per workgroup -> 100% warp occupancy on gfx936 (4 warps × 64 = 256 threads),
  zero masking along dim 128/48, shared `cos`/`sin` L1 reuse between Q and K.
- Writes contiguous `q_out` & `k_out` (`[N, H, 128]`) ready for Attention v6.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ninetoothed as nt
import ninetoothed.language as ntl

HEAD_DIM = 128
HALF_ROTARY_DIM = 48
CHUNK_D = 16
BLOCK_T = 16

ENTRY_QK_NORM_ROPE = "ss5_v6_qk_norm_rope"


def qk_norm_rope_arrangement(
    q_in, k_in, q_weight, k_weight, cos_cache, sin_cache, positions, eps, q_out, k_out
):
    # Tile [N, H, 128] into outer (cdiv(N, BLOCK_T), H, 1), middle (8 chunks,), inner (BLOCK_T, 16)
    def _arrange_qk(t):
        arranged = t.tile((BLOCK_T, 1, CHUNK_D)).tile((1, 1, -1))
        arranged.dtype = arranged.dtype.squeeze((0, 1))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze(1)
        return arranged

    qt = _arrange_qk(q_in)
    kt = _arrange_qk(k_in)
    qot = _arrange_qk(q_out)
    kot = _arrange_qk(k_out)

    # Weight [128] -> outer (cdiv(N, BLOCK_T), H, 1), middle (8,), inner (16,)
    def _arrange_w(w):
        return (
            w.tile((CHUNK_D,))
            .tile((-1,))
            .unsqueeze(0)
            .unsqueeze(0)
            .expand((qt.shape[0], qt.shape[1], 1))
        )

    qwt = _arrange_w(q_weight)
    kwt = _arrange_w(k_weight)

    # positions, cos_cache, sin_cache stay untiled so the kernel indexes via exact q_in token offsets
    return qt, kt, qwt, kwt, cos_cache, sin_cache, positions, eps, qot, kot


def qk_norm_rope_application(
    q_in, k_in, q_weight, k_weight, cos_cache, sin_cache, positions, eps, q_out, k_out
):
    eps_f32 = ntl.cast(eps, ntl.float32)

    # Gather cos/sin [BLOCK_T, 16] x 3 chunks using positions[tok] (exact parity with mropeKernel)
    tok_ids = q_in[0].offsets(0)
    tok_len = q_in.source.shape[0]
    raw_pos = ntl.cast(
        ntl.load(
            positions.data_ptr() + tok_ids * positions.stride(0),
            mask=tok_ids < tok_len,
            other=0,
        ),
        ntl.int64,
    )
    max_pos = ntl.cast(cos_cache.shape[0], ntl.int64)
    pos = ntl.where((raw_pos >= 0) & (raw_pos < max_pos), raw_pos, 0)
    d_off = ntl.arange(0, 16)[None, :]
    cos_base = cos_cache.data_ptr() + pos[:, None] * cos_cache.stride(0)
    sin_base = sin_cache.data_ptr() + pos[:, None] * sin_cache.stride(0)

    c0 = ntl.cast(ntl.load(cos_base + d_off), ntl.float32)
    c1 = ntl.cast(ntl.load(cos_base + (16 + d_off)), ntl.float32)
    c2 = ntl.cast(ntl.load(cos_base + (32 + d_off)), ntl.float32)
    s0 = ntl.cast(ntl.load(sin_base + d_off), ntl.float32)
    s1 = ntl.cast(ntl.load(sin_base + (16 + d_off)), ntl.float32)
    s2 = ntl.cast(ntl.load(sin_base + (32 + d_off)), ntl.float32)

    # --- Q: RMSNorm(128) + MRoPE(96/128) ---
    q0 = ntl.cast(q_in[0], ntl.float32)
    q1 = ntl.cast(q_in[1], ntl.float32)
    q2 = ntl.cast(q_in[2], ntl.float32)
    q3 = ntl.cast(q_in[3], ntl.float32)
    q4 = ntl.cast(q_in[4], ntl.float32)
    q5 = ntl.cast(q_in[5], ntl.float32)
    q6 = ntl.cast(q_in[6], ntl.float32)
    q7 = ntl.cast(q_in[7], ntl.float32)

    q_ss = (
        q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
        + q4 * q4 + q5 * q5 + q6 * q6 + q7 * q7
    )
    q_inv = ntl.rsqrt(ntl.sum(q_ss, 1) * (1.0 / 128.0) + eps_f32)[:, None]

    # Exact BF16 rounding boundary matching norm_q -> mrope
    nq0 = ntl.cast(ntl.cast(q0 * q_inv * ntl.cast(q_weight[0], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq1 = ntl.cast(ntl.cast(q1 * q_inv * ntl.cast(q_weight[1], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq2 = ntl.cast(ntl.cast(q2 * q_inv * ntl.cast(q_weight[2], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq3 = ntl.cast(ntl.cast(q3 * q_inv * ntl.cast(q_weight[3], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq4 = ntl.cast(ntl.cast(q4 * q_inv * ntl.cast(q_weight[4], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq5 = ntl.cast(ntl.cast(q5 * q_inv * ntl.cast(q_weight[5], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nq6 = ntl.cast(q6 * q_inv * ntl.cast(q_weight[6], ntl.float32)[None, :], ntl.bfloat16)
    nq7 = ntl.cast(q7 * q_inv * ntl.cast(q_weight[7], ntl.float32)[None, :], ntl.bfloat16)

    q_out[0] = ntl.cast(nq0 * c0 - nq3 * s0, ntl.bfloat16)
    q_out[3] = ntl.cast(nq3 * c0 + nq0 * s0, ntl.bfloat16)
    q_out[1] = ntl.cast(nq1 * c1 - nq4 * s1, ntl.bfloat16)
    q_out[4] = ntl.cast(nq4 * c1 + nq1 * s1, ntl.bfloat16)
    q_out[2] = ntl.cast(nq2 * c2 - nq5 * s2, ntl.bfloat16)
    q_out[5] = ntl.cast(nq5 * c2 + nq2 * s2, ntl.bfloat16)
    q_out[6] = nq6
    q_out[7] = nq7

    # --- K: RMSNorm(128) + MRoPE(96/128) ---
    k0 = ntl.cast(k_in[0], ntl.float32)
    k1 = ntl.cast(k_in[1], ntl.float32)
    k2 = ntl.cast(k_in[2], ntl.float32)
    k3 = ntl.cast(k_in[3], ntl.float32)
    k4 = ntl.cast(k_in[4], ntl.float32)
    k5 = ntl.cast(k_in[5], ntl.float32)
    k6 = ntl.cast(k_in[6], ntl.float32)
    k7 = ntl.cast(k_in[7], ntl.float32)

    k_ss = (
        k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3
        + k4 * k4 + k5 * k5 + k6 * k6 + k7 * k7
    )
    k_inv = ntl.rsqrt(ntl.sum(k_ss, 1) * (1.0 / 128.0) + eps_f32)[:, None]

    nk0 = ntl.cast(ntl.cast(k0 * k_inv * ntl.cast(k_weight[0], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk1 = ntl.cast(ntl.cast(k1 * k_inv * ntl.cast(k_weight[1], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk2 = ntl.cast(ntl.cast(k2 * k_inv * ntl.cast(k_weight[2], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk3 = ntl.cast(ntl.cast(k3 * k_inv * ntl.cast(k_weight[3], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk4 = ntl.cast(ntl.cast(k4 * k_inv * ntl.cast(k_weight[4], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk5 = ntl.cast(ntl.cast(k5 * k_inv * ntl.cast(k_weight[5], ntl.float32)[None, :], ntl.bfloat16), ntl.float32)
    nk6 = ntl.cast(k6 * k_inv * ntl.cast(k_weight[6], ntl.float32)[None, :], ntl.bfloat16)
    nk7 = ntl.cast(k7 * k_inv * ntl.cast(k_weight[7], ntl.float32)[None, :], ntl.bfloat16)

    k_out[0] = ntl.cast(nk0 * c0 - nk3 * s0, ntl.bfloat16)
    k_out[3] = ntl.cast(nk3 * c0 + nk0 * s0, ntl.bfloat16)
    k_out[1] = ntl.cast(nk1 * c1 - nk4 * s1, ntl.bfloat16)
    k_out[4] = ntl.cast(nk4 * c1 + nk1 * s1, ntl.bfloat16)
    k_out[2] = ntl.cast(nk2 * c2 - nk5 * s2, ntl.bfloat16)
    k_out[5] = ntl.cast(nk5 * c2 + nk2 * s2, ntl.bfloat16)
    k_out[6] = nk6
    k_out[7] = nk7


def make_qk_norm_rope_tensors():
    q_in = nt.Tensor(shape=(None, None, HEAD_DIM), dtype=nt.bfloat16, other=0.0, name="q_in")
    k_in = nt.Tensor(shape=q_in.shape, dtype=nt.bfloat16, other=0.0, name="k_in")
    q_weight = nt.Tensor(shape=(HEAD_DIM,), dtype=nt.bfloat16, name="q_weight")
    k_weight = nt.Tensor(shape=(HEAD_DIM,), dtype=nt.bfloat16, name="k_weight")
    cos_cache = nt.Tensor(shape=(None, HALF_ROTARY_DIM), dtype=nt.bfloat16, name="cos_cache")
    sin_cache = nt.Tensor(shape=cos_cache.shape, dtype=nt.bfloat16, name="sin_cache")
    positions = nt.Tensor(shape=(q_in.shape[0],), dtype=nt.int64, other=0, name="positions")
    eps = nt.Tensor(0, dtype=nt.float32, name="eps")
    q_out = nt.Tensor(shape=q_in.shape, dtype=nt.bfloat16, name="q_out")
    k_out = nt.Tensor(shape=q_in.shape, dtype=nt.bfloat16, name="k_out")
    return (q_in, k_in, q_weight, k_weight, cos_cache, sin_cache, positions, eps, q_out, k_out)


def compile_qk_norm_rope(
    destination: Path,
    *,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    report: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(destination) / "aot" / ENTRY_QK_NORM_ROPE
    ev_dir = Path(destination) / "native" / ENTRY_QK_NORM_ROPE

    def _variants(names, ts, find):
        cont = []
        for n in names:
            t = find(ts, n)
            if t is not None and t.source.ndim >= 1:
                cont.append((n, t.source.ndim - 1))
        return [("gfx936", (), tuple(cont), nt.int32, nt.int32)]

    so_path = nt.make(
        qk_norm_rope_arrangement,
        qk_norm_rope_application,
        make_qk_norm_rope_tensors(),
        caller="hip",
        kernel_name=ENTRY_QK_NORM_ROPE,
        output_dir=out_dir,
        num_warps=1,
        num_stages=1,
        target=target,
        backend_options={"waves_per_eu": 2, "allow_flush_denorm": True},
        compiler_knobs={"use_buffer_ops": False},
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_variants,
        target_lds_limit=target_lds_limit,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=report,
    )
    return Path(so_path)
