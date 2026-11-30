#!/usr/bin/env python3
"""Generate all NineToothed 0.26.0+ss5.2 HIP AOT operator libraries for gfx936."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil

from common import sha256, write_json

ALL_CASES = (
    "attention",
    "adaln",
    "gate",
    "rmsnorm_adaln",
    "gated_rmsnorm_adaln",
    "indexed_gate",
    "qk_norm_rope",
    "swiglu",
    "causal_attention",
)


def _build_standalone_2d(destination: Path, case: str, lds_limit: int, report: dict) -> tuple[str, Path]:
    import ninetoothed as nt
    import fusion as kernels

    name = f"ss5_s3_{case}"
    names = (
        ("normalized", "scale", "shift", "output")
        if case == "adaln"
        else ("residual", "branch", "gate", "output")
    )
    first = nt.Tensor(shape=(None, 5376), dtype=nt.bfloat16, name=names[0])
    tensors = (first,) + tuple(nt.Tensor(shape=first.shape, dtype=nt.bfloat16, name=n) for n in names[1:])

    def _variants(arg_names, ts, find):
        if tuple(arg_names) != names:
            raise ValueError(f"Unexpected tensor ABI for {name}: {arg_names}")
        return [("gfx936", (), tuple((n, 1) for n in arg_names), nt.int32, nt.int32)]

    out_dir = destination / "aot" / f"aot_{case}"
    ev_dir = destination / "native" / f"aot_{case}"
    meta = {}
    so_path = nt.make(
        kernels.elementwise_arrangement,
        getattr(kernels, f"{case}_application"),
        tensors,
        caller="hip",
        kernel_name=name,
        output_dir=out_dir,
        num_warps=1,
        num_stages=1,
        target="hip:gfx936:64",
        backend_options={"waves_per_eu": 4, "allow_flush_denorm": True},
        compiler_knobs={"use_buffer_ops": False},
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_variants,
        target_lds_limit=lds_limit,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=meta,
    )
    report.update(meta)
    return name, Path(so_path)


def _run_one(case: str, destination: Path, prefix: Path, lds_limit: int, schedule_json: Path | None) -> dict:
    from attention_v6 import (
        CAUSAL_DEFAULT_SCHEDULE,
        CAUSAL_ENTRY,
        ENTRY as ATTN_ENTRY,
        compile_attention_v6,
        load_selected_schedule,
    )
    from fused_norm_adaln import (
        ENTRY_GATED_RMSNORM_ADALN,
        ENTRY_INDEXED_GATE,
        ENTRY_RMSNORM_ADALN,
        compile_gated_res_rmsnorm_adaln,
        compile_indexed_gated_residual,
        compile_rmsnorm_indexed_adaln,
    )
    from fused_qk_norm_rope import ENTRY_QK_NORM_ROPE, compile_qk_norm_rope
    from fused_swiglu import ENTRY_SWIGLU, compile_swiglu

    case_dir = destination / case
    case_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "case": case,
        "completed": False,
        "target_lds_limit": lds_limit,
        "environment": {
            n: importlib.metadata.version(n)
            for n in ("torch", "triton", "numpy", "ninetoothed")
        },
    }

    if case == "attention":
        sched = load_selected_schedule(schedule_json)
        name = ATTN_ENTRY
        library = compile_attention_v6(case_dir, sched, causal=False, target_lds_limit=lds_limit, report=report)
    elif case == "causal_attention":
        sched = CAUSAL_DEFAULT_SCHEDULE
        name = CAUSAL_ENTRY
        library = compile_attention_v6(case_dir, sched, causal=True, target_lds_limit=lds_limit, report=report)
    elif case in ("adaln", "gate"):
        name, library = _build_standalone_2d(case_dir, case, lds_limit, report)
    elif case == "rmsnorm_adaln":
        name = ENTRY_RMSNORM_ADALN
        library = compile_rmsnorm_indexed_adaln(case_dir, target_lds_limit=lds_limit, report=report)
    elif case == "gated_rmsnorm_adaln":
        name = ENTRY_GATED_RMSNORM_ADALN
        library = compile_gated_res_rmsnorm_adaln(case_dir, target_lds_limit=lds_limit, report=report)
    elif case == "indexed_gate":
        name = ENTRY_INDEXED_GATE
        library = compile_indexed_gated_residual(case_dir, target_lds_limit=lds_limit, report=report)
    elif case == "qk_norm_rope":
        name = ENTRY_QK_NORM_ROPE
        library = compile_qk_norm_rope(case_dir, target_lds_limit=lds_limit, report=report)
    elif case == "swiglu":
        name = ENTRY_SWIGLU
        library = compile_swiglu(case_dir, target_lds_limit=lds_limit, report=report)
    else:
        raise ValueError(f"Unknown case: {case}")

    (prefix / "lib").mkdir(parents=True, exist_ok=True)
    (prefix / "include").mkdir(parents=True, exist_ok=True)
    target_so = prefix / "lib" / f"lib{name}.so"
    shutil.copyfile(library, target_so)
    generated = library.parent
    for header in (f"{name}.h", "ninetoothed.h"):
        src_hdr = generated / header
        if src_hdr.is_file():
            shutil.copyfile(src_hdr, prefix / "include" / header)

    report.update(completed=True, installed_library=str(target_so), installed_sha256=sha256(target_so))
    write_json(case_dir / "build.json", report)
    print(json.dumps({"case": case, "library": str(target_so), "sha256": sha256(target_so)}), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*ALL_CASES, "all"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--schedule-json", type=Path, default=None)
    parser.add_argument(
        "--target-from-pack-a",
        type=Path,
        default=None,
        help="Optional completed gfx936 Pack A summary JSON for host-only AOT builds",
    )
    args = parser.parse_args()

    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    os.environ["SS5_ROUND1_CACHE_SCOPE"] = str(destination / "cache")
    os.environ.setdefault("TRITON_CACHE_MANAGER", "triton_cache:WorkspaceCacheManager")
    for variable, relative in {
        "NINETOOTHED_CACHE_DIR": "cache/ninetoothed",
        "TRITON_CACHE_DIR": "cache/triton",
        "TRITON_DUMP_DIR": "cache/triton-dump",
        "TRITON_OVERRIDE_DIR": "cache/triton-override",
        "TMPDIR": "tmp",
        "TMP": "tmp",
        "TEMP": "tmp",
    }.items():
        path = destination / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)

    if args.target_from_pack_a is not None:
        evidence = json.loads(args.target_from_pack_a.read_bytes())
        lds_limit = int(evidence["lds_limit"])
        if lds_limit <= 0 or not evidence.get("winner"):
            raise ValueError("Expected a completed Pack A report with a measured LDS limit")
        print(
            f"AOT_TARGET=hip:gfx936:64 LDS_LIMIT={lds_limit} PACK_A_REPORT={args.target_from_pack_a}",
            flush=True,
        )
    else:
        import torch
        from triton.runtime import driver

        device = next(
            (
                index
                for index in range(torch.cuda.device_count())
                if getattr(torch.cuda.get_device_properties(index), "gcnArchName", "").split(":", 1)[0] == "gfx936"
            ),
            None,
        )
        if device is None:
            raise RuntimeError("Use a session with a gfx936 device to compile AOT kernels")
        torch.cuda.set_device(device)
        target = driver.active.get_current_target()
        if (target.backend, target.arch, target.warp_size) != ("hip", "gfx936", 64):
            raise ValueError(f"Unexpected target: {target}")
        lds_limit = int(driver.active.utils.get_device_properties(device)["max_shared_mem"])

    prefix = args.prefix.resolve()
    prefix.mkdir(parents=True, exist_ok=True)
    cases = ALL_CASES if args.case == "all" else (args.case,)
    for case in cases:
        _run_one(case, destination, prefix, lds_limit, args.schedule_json)


if __name__ == "__main__":
    main()
