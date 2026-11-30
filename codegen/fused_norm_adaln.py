"""Fused NineToothed RMSNorm(5376) + Indexed-AdaLN + Indexed-GatedResidual operators.

Eliminates the 1.78 GiB/layer `gather_rows(modulation, adaln_indices)` materialization
and fuses multi-pass HBM traffic (RMSNorm + AdaLN + GatedResidual) into single-pass
2D row-tiled NineToothed kernels on gfx936 (`5376 = 21 * 256`, 0 masks, 0 sdiv).

Three AOT libraries are produced:
1. `ss5_v6_rmsnorm_indexed_adaln`:
   `out = AdaLN(RMSNorm(x, weight, eps), scale_table[idx], shift_table[idx])`
   Used at block 0 entry and `MiniMaxH3OutputNorm`.
2. `ss5_v6_gated_res_rmsnorm_adaln`:
   `out_res = residual + gate_table[gate_idx] * branch`
   `out_mod = AdaLN(RMSNorm(out_res, weight, eps), scale_table[adaln_idx], shift_table[adaln_idx])`
   Fuses 6 memory passes (gate_mul, res_add, rmsnorm pass1/pass2, adaln_mul, adaln_add)
   + eliminates 2 `gather_rows` tensors per transition (100 transitions/step).
3. `ss5_v6_indexed_gated_residual`:
   `out = residual + gate_table[idx] * branch`
   2D `(1, 256)` unmasked tile reading `gate_table` directly from L2.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ninetoothed as nt
import ninetoothed.language as ntl

HIDDEN_SIZE = 5376
CHUNK_SIZE = 256
NUM_CHUNKS = HIDDEN_SIZE // CHUNK_SIZE  # 21 exact chunks (zero remainder, zero masks)

ENTRY_RMSNORM_ADALN = "ss5_v6_rmsnorm_indexed_adaln"
ENTRY_GATED_RMSNORM_ADALN = "ss5_v6_gated_res_rmsnorm_adaln"
ENTRY_INDEXED_GATE = "ss5_v6_indexed_gated_residual"

DEFAULT_HIP_OPTIONS = {
    "waves_per_eu": 2,
    "allow_flush_denorm": True,
}
# DTK 26.04 LLVM backend leaves unresolved `llvm.amdgcn.make.buffer.rsrc.*` intrinsics
# on 1D/2D buffer-op lowering for fused elementwise/norm kernels; keep disabled.
DEFAULT_HIP_KNOBS = {
    "use_buffer_ops": False,
}


# ---------------------------------------------------------------------------
# 1. RMSNorm(5376) + Indexed-AdaLN
# ---------------------------------------------------------------------------


def rmsnorm_indexed_adaln_arrangement(x, weight, indices, scale_table, shift_table, eps, output):
    x_t = x.tile((1, CHUNK_SIZE)).tile((1, -1))
    x_t.dtype = x_t.dtype.squeeze(0)
    x_t.dtype.dtype = x_t.dtype.dtype.squeeze(0)

    out_t = output.tile((1, CHUNK_SIZE)).tile((1, -1))
    out_t.dtype = out_t.dtype.squeeze(0)
    out_t.dtype.dtype = out_t.dtype.dtype.squeeze(0)

    w_t = weight.tile((CHUNK_SIZE,)).tile((-1,)).unsqueeze(0).expand((x_t.shape[0], 1))

    return x_t, w_t, indices, scale_table, shift_table, eps, out_t


def rmsnorm_indexed_adaln_application(x, weight, indices, scale_table, shift_table, eps, output):
    row_id = ntl.program_id(0)
    mod_row = ntl.load(indices.data_ptr() + row_id * indices.stride(0))
    scale_base = scale_table.data_ptr() + mod_row * scale_table.stride(0)
    shift_base = shift_table.data_ptr() + mod_row * shift_table.stride(0)
    col_base = ntl.arange(0, 256)

    sum_sq = ntl.zeros((256,), dtype=ntl.float32)
    for c in range(21):
        xf = ntl.cast(x[c], ntl.float32)
        sum_sq = sum_sq + xf * xf
    inv_rms = ntl.rsqrt(ntl.sum(sum_sq, 0) * (1.0 / 5376.0) + ntl.cast(eps, ntl.float32))

    for c in range(21):
        xf = ntl.cast(x[c], ntl.float32)
        wf = ntl.cast(weight[c], ntl.float32)
        norm_bf16 = ntl.cast(xf * inv_rms * wf, ntl.bfloat16)
        norm_f32 = ntl.cast(norm_bf16, ntl.float32)

        col_offs = c * 256 + col_base
        sc = ntl.cast(ntl.load(scale_base + col_offs), ntl.float32)
        sh = ntl.cast(ntl.load(shift_base + col_offs), ntl.float32)

        prod = ntl.cast(norm_f32 * sc, ntl.bfloat16)
        part = ntl.cast(norm_f32 + ntl.cast(prod, ntl.float32), ntl.bfloat16)
        output[c] = ntl.cast(ntl.cast(part, ntl.float32) + sh, ntl.bfloat16)


def make_rmsnorm_indexed_adaln_tensors():
    x = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="x")
    weight = nt.Tensor(shape=(HIDDEN_SIZE,), dtype=nt.bfloat16, name="weight")
    indices = nt.Tensor(shape=(x.shape[0],), dtype=nt.int64, name="indices")
    scale_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="scale_table")
    shift_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="shift_table")
    eps = nt.Tensor(0, dtype=nt.float32, name="eps")
    output = nt.Tensor(shape=x.shape, dtype=nt.bfloat16, name="output")
    return (x, weight, indices, scale_table, shift_table, eps, output)


# ---------------------------------------------------------------------------
# 2. Indexed-GatedResidual + RMSNorm(5376) + Indexed-AdaLN
# ---------------------------------------------------------------------------


def gated_res_rmsnorm_adaln_arrangement(
    residual,
    branch,
    gate_table,
    gate_indices,
    weight,
    scale_table,
    shift_table,
    adaln_indices,
    eps,
    out_residual,
    out_modulated,
):
    res_t = residual.tile((1, CHUNK_SIZE)).tile((1, -1))
    res_t.dtype = res_t.dtype.squeeze(0)
    res_t.dtype.dtype = res_t.dtype.dtype.squeeze(0)

    br_t = branch.tile((1, CHUNK_SIZE)).tile((1, -1))
    br_t.dtype = br_t.dtype.squeeze(0)
    br_t.dtype.dtype = br_t.dtype.dtype.squeeze(0)

    out_res_t = out_residual.tile((1, CHUNK_SIZE)).tile((1, -1))
    out_res_t.dtype = out_res_t.dtype.squeeze(0)
    out_res_t.dtype.dtype = out_res_t.dtype.dtype.squeeze(0)

    out_mod_t = out_modulated.tile((1, CHUNK_SIZE)).tile((1, -1))
    out_mod_t.dtype = out_mod_t.dtype.squeeze(0)
    out_mod_t.dtype.dtype = out_mod_t.dtype.dtype.squeeze(0)

    w_t = weight.tile((CHUNK_SIZE,)).tile((-1,)).unsqueeze(0).expand((res_t.shape[0], 1))

    return (
        res_t,
        br_t,
        gate_table,
        gate_indices,
        w_t,
        scale_table,
        shift_table,
        adaln_indices,
        eps,
        out_res_t,
        out_mod_t,
    )


def gated_res_rmsnorm_adaln_application(
    residual,
    branch,
    gate_table,
    gate_indices,
    weight,
    scale_table,
    shift_table,
    adaln_indices,
    eps,
    out_residual,
    out_modulated,
):
    row_id = ntl.program_id(0)
    g_row = ntl.load(gate_indices.data_ptr() + row_id * gate_indices.stride(0))
    a_row = ntl.load(adaln_indices.data_ptr() + row_id * adaln_indices.stride(0))

    gate_base = gate_table.data_ptr() + g_row * gate_table.stride(0)
    scale_base = scale_table.data_ptr() + a_row * scale_table.stride(0)
    shift_base = shift_table.data_ptr() + a_row * shift_table.stride(0)
    col_base = ntl.arange(0, 256)

    # Pass 1: fused gated residual -> write out_residual (stays L1-hot) + accumulate sum_sq
    sum_sq = ntl.zeros((256,), dtype=ntl.float32)
    for c in range(21):
        col_offs = c * 256 + col_base
        g = ntl.cast(ntl.load(gate_base + col_offs), ntl.float32)
        b = ntl.cast(branch[c], ntl.float32)
        r = ntl.cast(residual[c], ntl.float32)
        prod = ntl.cast(g * b, ntl.bfloat16)
        res_bf16 = ntl.cast(r + ntl.cast(prod, ntl.float32), ntl.bfloat16)
        out_residual[c] = res_bf16
        res_f32 = ntl.cast(res_bf16, ntl.float32)
        sum_sq = sum_sq + res_f32 * res_f32

    inv_rms = ntl.rsqrt(ntl.sum(sum_sq, 0) * (1.0 / 5376.0) + ntl.cast(eps, ntl.float32))

    # Pass 2: reload L1-resident out_residual -> RMSNorm + Indexed-AdaLN
    for c in range(21):
        col_offs = c * 256 + col_base
        xf = ntl.cast(out_residual[c], ntl.float32)
        wf = ntl.cast(weight[c], ntl.float32)
        norm_bf16 = ntl.cast(xf * inv_rms * wf, ntl.bfloat16)
        norm_f32 = ntl.cast(norm_bf16, ntl.float32)

        sc = ntl.cast(ntl.load(scale_base + col_offs), ntl.float32)
        sh = ntl.cast(ntl.load(shift_base + col_offs), ntl.float32)

        prod = ntl.cast(norm_f32 * sc, ntl.bfloat16)
        part = ntl.cast(norm_f32 + ntl.cast(prod, ntl.float32), ntl.bfloat16)
        out_modulated[c] = ntl.cast(ntl.cast(part, ntl.float32) + sh, ntl.bfloat16)


def make_gated_res_rmsnorm_adaln_tensors():
    residual = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="residual")
    branch = nt.Tensor(shape=residual.shape, dtype=nt.bfloat16, name="branch")
    gate_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="gate_table")
    gate_indices = nt.Tensor(shape=(residual.shape[0],), dtype=nt.int64, name="gate_indices")
    weight = nt.Tensor(shape=(HIDDEN_SIZE,), dtype=nt.bfloat16, name="weight")
    scale_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="scale_table")
    shift_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="shift_table")
    adaln_indices = nt.Tensor(shape=(residual.shape[0],), dtype=nt.int64, name="adaln_indices")
    eps = nt.Tensor(0, dtype=nt.float32, name="eps")
    out_residual = nt.Tensor(shape=residual.shape, dtype=nt.bfloat16, name="out_residual")
    out_modulated = nt.Tensor(shape=residual.shape, dtype=nt.bfloat16, name="out_modulated")
    return (
        residual,
        branch,
        gate_table,
        gate_indices,
        weight,
        scale_table,
        shift_table,
        adaln_indices,
        eps,
        out_residual,
        out_modulated,
    )


# ---------------------------------------------------------------------------
# 3. Standalone Indexed-GatedResidual (2D unmasked (1, 256) tile)
# ---------------------------------------------------------------------------


def indexed_gated_residual_arrangement(residual, branch, gate_table, indices, output):
    res_t = residual.tile((1, CHUNK_SIZE))
    res_t.dtype = res_t.dtype.squeeze(0)
    br_t = branch.tile((1, CHUNK_SIZE))
    br_t.dtype = br_t.dtype.squeeze(0)
    out_t = output.tile((1, CHUNK_SIZE))
    out_t.dtype = out_t.dtype.squeeze(0)
    return res_t, br_t, gate_table, indices, out_t


def indexed_gated_residual_application(residual, branch, gate_table, indices, output):
    # With 2D grid (21, N): program_id(0) = col chunk [0..20], program_id(1) = row [0..N-1]
    col_chunk = ntl.program_id(0)
    row_id = ntl.program_id(1)
    g_row = ntl.load(indices.data_ptr() + row_id * indices.stride(0))
    col_offs = col_chunk * 256 + ntl.arange(0, 256)
    g = ntl.cast(ntl.load(gate_table.data_ptr() + g_row * gate_table.stride(0) + col_offs), ntl.float32)
    b = ntl.cast(branch, ntl.float32)
    r = ntl.cast(residual, ntl.float32)
    prod = ntl.cast(g * b, ntl.bfloat16)
    output = ntl.cast(r + ntl.cast(prod, ntl.float32), ntl.bfloat16)  # noqa: F841


def make_indexed_gated_residual_tensors():
    residual = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="residual")
    branch = nt.Tensor(shape=residual.shape, dtype=nt.bfloat16, name="branch")
    gate_table = nt.Tensor(shape=(None, HIDDEN_SIZE), dtype=nt.bfloat16, name="gate_table")
    indices = nt.Tensor(shape=(residual.shape[0],), dtype=nt.int64, name="indices")
    output = nt.Tensor(shape=residual.shape, dtype=nt.bfloat16, name="output")
    return (residual, branch, gate_table, indices, output)


# ---------------------------------------------------------------------------
# Native HIP AOT compilers
# ---------------------------------------------------------------------------


def _contig_last_dim(names, ts, find):
    cont = []
    for n in names:
        t = find(ts, n)
        if t is not None and t.source.ndim >= 1:
            cont.append((n, t.source.ndim - 1))
    return [("gfx936", (), tuple(cont), nt.int32, nt.int32)]


def compile_rmsnorm_indexed_adaln(
    destination: Path,
    *,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    report: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(destination) / "aot" / ENTRY_RMSNORM_ADALN
    ev_dir = Path(destination) / "native" / ENTRY_RMSNORM_ADALN
    so_path = nt.make(
        rmsnorm_indexed_adaln_arrangement,
        rmsnorm_indexed_adaln_application,
        make_rmsnorm_indexed_adaln_tensors(),
        caller="hip",
        kernel_name=ENTRY_RMSNORM_ADALN,
        output_dir=out_dir,
        num_warps=1,
        num_stages=1,
        target=target,
        backend_options={**DEFAULT_HIP_OPTIONS, "waves_per_eu": 4},
        compiler_knobs=DEFAULT_HIP_KNOBS,
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_contig_last_dim,
        target_lds_limit=target_lds_limit,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=report,
    )
    return Path(so_path)


def compile_gated_res_rmsnorm_adaln(
    destination: Path,
    *,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    report: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(destination) / "aot" / ENTRY_GATED_RMSNORM_ADALN
    ev_dir = Path(destination) / "native" / ENTRY_GATED_RMSNORM_ADALN
    so_path = nt.make(
        gated_res_rmsnorm_adaln_arrangement,
        gated_res_rmsnorm_adaln_application,
        make_gated_res_rmsnorm_adaln_tensors(),
        caller="hip",
        kernel_name=ENTRY_GATED_RMSNORM_ADALN,
        output_dir=out_dir,
        num_warps=1,
        num_stages=1,
        target=target,
        backend_options={**DEFAULT_HIP_OPTIONS, "waves_per_eu": 4},
        compiler_knobs=DEFAULT_HIP_KNOBS,
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_contig_last_dim,
        target_lds_limit=target_lds_limit,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=report,
    )
    return Path(so_path)


def compile_indexed_gated_residual(
    destination: Path,
    *,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    report: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(destination) / "aot" / ENTRY_INDEXED_GATE
    ev_dir = Path(destination) / "native" / ENTRY_INDEXED_GATE
    so_path = nt.make(
        indexed_gated_residual_arrangement,
        indexed_gated_residual_application,
        make_indexed_gated_residual_tensors(),
        caller="hip",
        kernel_name=ENTRY_INDEXED_GATE,
        output_dir=out_dir,
        num_warps=1,
        num_stages=1,
        target=target,
        backend_options={**DEFAULT_HIP_OPTIONS, "waves_per_eu": 4},
        compiler_knobs=DEFAULT_HIP_KNOBS,
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_contig_last_dim,
        target_lds_limit=target_lds_limit,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=report,
    )
    return Path(so_path)
