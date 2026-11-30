"""Vectorized 2D NineToothed SwiGLU kernel for MiniMax-H3 MLP (`ss5_v6_swiglu`).

Replaces InfiniCore's scalar `SwiGLUCudaKernel` (which executes 3 integer divisions
+ 3 modulos + 2-byte scalar loads per element, costing 53.2 ms/step) with a 2D
tiled `(BLOCK_R=4, BLOCK_C=256)` NineToothed kernel supporting strided
`GateUpParallelLinear` views directly (`FFN_local = 1792` on TP=8, `3584` on TP=4).

Exact InfiniCore argument convention: `swiglu(up, gate)` computes
  `output = bf16(f32(gate) * sigmoid(f32(gate)) * f32(up))`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ninetoothed as nt
import ninetoothed.language as ntl

BLOCK_R = 4
BLOCK_C = 256
ENTRY_SWIGLU = "ss5_v6_swiglu"


def swiglu_arrangement(up, gate, output):
    return (
        up.tile((BLOCK_R, BLOCK_C)),
        gate.tile((BLOCK_R, BLOCK_C)),
        output.tile((BLOCK_R, BLOCK_C)),
    )


def swiglu_application(up, gate, output):
    g = ntl.cast(gate, ntl.float32)
    u = ntl.cast(up, ntl.float32)
    sig = ntl.sigmoid(g)
    output = ntl.cast((g * sig) * u, ntl.bfloat16)  # noqa: F841


def make_swiglu_tensors():
    up = nt.Tensor(shape=(None, None), dtype=nt.bfloat16, name="up")
    gate = nt.Tensor(shape=up.shape, dtype=nt.bfloat16, name="gate")
    output = nt.Tensor(shape=up.shape, dtype=nt.bfloat16, name="output")
    return (up, gate, output)


def compile_swiglu(
    destination: Path,
    *,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    report: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path(destination) / "aot" / ENTRY_SWIGLU
    ev_dir = Path(destination) / "native" / ENTRY_SWIGLU

    def _variants(names, ts, find):
        return [("gfx936", (), tuple((n, 1) for n in names), nt.int32, nt.int32)]

    so_path = nt.make(
        swiglu_arrangement,
        swiglu_application,
        make_swiglu_tensors(),
        caller="hip",
        kernel_name=ENTRY_SWIGLU,
        output_dir=out_dir,
        num_warps=2,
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
