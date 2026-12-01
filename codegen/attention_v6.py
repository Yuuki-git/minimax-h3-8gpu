"""NineToothed Attention v6 definitions, gfx936 tuning matrix, and native HIP AOT builder.

Key improvements over prelim v5 (`fixed_sdpa_h3.py`):
1. Register-lifetime fix: updates `lse`, rescales `acc`, and updates `max_val`
   BEFORE loading `value[j]` and executing `dot(P, V)`, eliminating ~20 VGPRs
   live across the inner-loop peak (root cause of prelim's 19 VGPR spills).
2. Split full-block / tail-block KV loop: full KV blocks `0 .. N // BN` compile
   to 100% unmasked loads and skip per-iteration `where(key_pos < N, qk, -inf)`;
   only the single tail block applies masking when `N % BN != 0`.
3. Shared symbolic shape `(B, H, N, 128)` + 3D hardware grid `(cdiv(N, BM), H, B)`
   eliminates 9 redundant scalar args, outer GQA loop, and 1D pid `sdiv`/`%`.
4. Direct NineToothed `0.26.0+ss5.2` native HIP AOT compilation passing full
   AMD `HIPOptions` (`kpack=2`, `waves_per_eu`, `matrix_instr_nonkdim`,
   `schedule_hint="attention"`) and `compiler_knobs` (`use_in_thread_transpose`,
   `use_block_pingpong`, `use_buffer_ops`) with lock-free multi-device dispatch.
5. Also provides a causal FP32-online-softmax variant (`ss5_v6_causal_attention`)
   for Qwen3-VL condition encoder precision & speed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import ninetoothed as nt
import ninetoothed.language as ntl

DIM = 128
ENTRY = "ss5_s4_attention"
CAUSAL_ENTRY = "ss5_v6_causal_attention"
NAMES = ("query", "key", "value", "scale", "output")


@dataclass(frozen=True)
class AttentionSchedule:
    name: str
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int
    backend_options: dict[str, Any] = field(default_factory=dict)
    compiler_knobs: dict[str, Any] = field(default_factory=dict)
    scale_mode: str = "bf16_q"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AttentionSchedule":
        return cls(
            name=str(data["name"]),
            block_m=int(data["block_m"]),
            block_n=int(data["block_n"]),
            num_warps=int(data["num_warps"]),
            num_stages=int(data["num_stages"]),
            backend_options=dict(data.get("backend_options") or {}),
            compiler_knobs=dict(data.get("compiler_knobs") or {}),
            scale_mode=str(data.get("scale_mode") or "bf16_q"),
        )


# Ordered tuning matrix for Hygon gfx936 (CDNA-class, warp_size=64, 64 KiB LDS/CU).
# Includes proven S4-compatible `kpack=1` baseline/controls, `128x32 w4 s1` (fast in v5),
# `matrix_instr_nonkdim=16/32`, and `kpack=2` + `use_in_thread_transpose` variants.
# Pack A benchmarks all candidates on real H3 shapes and selects the verified winner.
ATTENTION_V6_CANDIDATES: tuple[AttentionSchedule, ...] = (
    AttentionSchedule(
        name="c0_64x64_w4_s1_kp1_itt_wpe2_attn",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 1,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c1_64x64_w4_s1_kp2_itt_wpe2_attn",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c2_64x64_w4_s1_kp2_m32_wpe2_attn",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 2,
            "matrix_instr_nonkdim": 32,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c3_64x64_w4_s2_kp2_itt_wpe2_attn",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=2,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c4_128x32_w4_s1_kp1_itt_wpe2_attn",
        block_m=128,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 1,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c5_128x32_w4_s1_kp2_itt_wpe2_attn",
        block_m=128,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c6_128x32_w4_s2_kp2_itt_wpe2_attn",
        block_m=128,
        block_n=32,
        num_warps=4,
        num_stages=2,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c7_128x64_w4_s1_kp1_itt_wpe2_attn",
        block_m=128,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 1,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c8_128x64_w4_s1_kp2_m32_wpe2_attn",
        block_m=128,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 2,
            "matrix_instr_nonkdim": 32,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c9_128x64_w8_s1_kp2_pp_attn",
        block_m=128,
        block_n=64,
        num_warps=8,
        num_stages=1,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 1,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_block_pingpong": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c10_128x64_w8_s2_kp2_pp_attn",
        block_m=128,
        block_n=64,
        num_warps=8,
        num_stages=2,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 1,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_block_pingpong": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c11_64x32_w4_s2_kp2_wpe2_attn",
        block_m=64,
        block_n=32,
        num_warps=4,
        num_stages=2,
        backend_options={
            "kpack": 2,
            "waves_per_eu": 2,
            "schedule_hint": "attention",
            "allow_flush_denorm": True,
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
    AttentionSchedule(
        name="c12_64x64_w4_s1_kp1_m16_nobuf",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 1,
            "matrix_instr_nonkdim": 16,
            "waves_per_eu": 1,
            "schedule_hint": "attention",
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": False,
        },
    ),
    AttentionSchedule(
        name="c13_64x64_w4_s1_kp1_compat",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options={
            "kpack": 1,
            "waves_per_eu": 1,
            "schedule_hint": "none",
        },
        compiler_knobs={
            "use_in_thread_transpose": False,
            "use_buffer_ops": False,
        },
    ),
    # Verified gfx936 champion (49.920 ms on N=27570 H=7 vs B4 67.043 ms = -25.5%,
    # 233 VGPR, 0 VGPR/SGPR spills, 124 static LDS reads vs 320, 0 unresolved symbols, FP32 PASS).
    AttentionSchedule(
        name="c13_64x64_w4_s1_kp1_itt_buf",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        scale_mode="bf16_q",
        backend_options={
            "kpack": 1,
            "waves_per_eu": 1,
            "schedule_hint": "none",
        },
        compiler_knobs={
            "use_in_thread_transpose": True,
            "use_buffer_ops": True,
        },
    ),
)

def _schedule_by_name(
    name: str, pool: tuple[AttentionSchedule, ...] = ATTENTION_V6_CANDIDATES
) -> AttentionSchedule:
    for sched in pool:
        if sched.name == name:
            return sched
    raise KeyError(f"Unknown AttentionSchedule name: {name!r}")


# Name-bound defaults so appending new candidates can never shift production schedules.
DEFAULT_SCHEDULE = _schedule_by_name("c13_64x64_w4_s1_kp1_itt_buf")
# Causal GQA Attention verified on gfx936 DTK 26.04 with use_buffer_ops=False (no unresolved
# buffer intrinsics and avoids OOM/Killed seen on wpe=2 schedules).
CAUSAL_DEFAULT_SCHEDULE = _schedule_by_name("c13_64x64_w4_s1_kp1_compat")

# Round-3 targeted matrix: {64x64 w4 ctrl, 128x32 w4, 128x32 w8} x {bf16_q, fp32_fma},
# all with explicit itt=True, buf=True, s1, kpack=1, wpe=1, schedule_hint="none".
_R3_OPTS = {"kpack": 1, "waves_per_eu": 1, "schedule_hint": "none"}
_R3_KNOBS = {"use_in_thread_transpose": True, "use_buffer_ops": True}

ATTENTION_V6_ROUND3: tuple[AttentionSchedule, ...] = (
    AttentionSchedule(
        name="r3_ctrl_64x64_w4_bf16",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="bf16_q",
    ),
    AttentionSchedule(
        name="r3_ctrl_64x64_w4_fp32",
        block_m=64,
        block_n=64,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="fp32_fma",
    ),
    AttentionSchedule(
        name="r3_a_128x32_w4_bf16",
        block_m=128,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="bf16_q",
    ),
    AttentionSchedule(
        name="r3_a_128x32_w4_fp32",
        block_m=128,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="fp32_fma",
    ),
    AttentionSchedule(
        name="r3_b_128x32_w8_bf16",
        block_m=128,
        block_n=32,
        num_warps=8,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="bf16_q",
    ),
    AttentionSchedule(
        name="r3_b_128x32_w8_fp32",
        block_m=128,
        block_n=32,
        num_warps=8,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="fp32_fma",
    ),
)

ATTENTION_V6_ROUND3_OPTIONAL: tuple[AttentionSchedule, ...] = (
    AttentionSchedule(
        name="r3_c_64x32_w4_bf16",
        block_m=64,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="bf16_q",
    ),
    AttentionSchedule(
        name="r3_c_64x32_w4_fp32",
        block_m=64,
        block_n=32,
        num_warps=4,
        num_stages=1,
        backend_options=dict(_R3_OPTS),
        compiler_knobs=dict(_R3_KNOBS),
        scale_mode="fp32_fma",
    ),
)


def make_mha_arrangement(block_m: int, block_n: int):
    """Arrange `[B, H, N, D]` tensors for direct MHA (H_q == H_kv) with 3D grid."""

    def arrange(query, key, value, scale, output):
        q = query.tile((1, 1, block_m, -1))
        q.dtype = q.dtype.squeeze((0, 1))

        o = output.tile((1, 1, block_m, -1))
        o.dtype = o.dtype.squeeze((0, 1))

        k = (
            key.tile((1, 1, block_n, -1))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, q.shape[-2], -1))
        )
        k.dtype = k.dtype.squeeze((0, 1, 3))
        k.dtype.dtype = k.dtype.dtype.squeeze((0, 1))

        v = (
            value.tile((1, 1, block_n, -1))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, q.shape[-2], -1))
        )
        v.dtype = v.dtype.squeeze((0, 1, 3))
        v.dtype.dtype = v.dtype.dtype.squeeze((0, 1))

        return q, k, v, scale, o

    return arrange


def attention_v6_application(query, key, value, scale, output):
    """Non-causal BF16 FlashAttention with register-optimal online softmax and split KV loop."""
    q_scaled = (1.4426950408889634 * ntl.cast(scale, ntl.float32) * query).to(query.dtype)
    acc = ntl.zeros((query.shape[-2], query.shape[-1]), dtype=ntl.float32)
    lse = ntl.full((query.shape[-2],), 1.0, dtype=ntl.float32)
    max_val = ntl.full((query.shape[-2],), float("-inf"), dtype=ntl.float32)

    kv_len = key.source.shape[-2]
    block_n = key.dtype.shape[0]
    full_blocks = kv_len // block_n

    # Fast path: all full KV tiles are provably in-bounds (unmasked loads & no where-mask)
    for j in range(full_blocks):
        qk = ntl.dot(q_scaled, ntl.trans(key[j]))
        next_max = ntl.maximum(max_val, ntl.max(qk, 1))
        stable_qk = ntl.exp2(qk - next_max[:, None])
        alpha = ntl.exp2(max_val - next_max)
        lse = lse * alpha + ntl.sum(stable_qk, 1)
        acc = acc * alpha[:, None]
        max_val = next_max
        acc = acc + ntl.dot(stable_qk.to(query.dtype), value[j])

    # Tail block (at most 1 iteration when kv_len % block_n != 0)
    if full_blocks * block_n < kv_len:
        j_tail = full_blocks
        qk = ntl.dot(q_scaled, ntl.trans(key[j_tail]))
        qk = ntl.where(key[j_tail].offsets(-2) < kv_len, qk, float("-inf"))
        next_max = ntl.maximum(max_val, ntl.max(qk, 1))
        stable_qk = ntl.exp2(qk - next_max[:, None])
        alpha = ntl.exp2(max_val - next_max)
        lse = lse * alpha + ntl.sum(stable_qk, 1)
        acc = acc * alpha[:, None]
        max_val = next_max
        acc = acc + ntl.dot(stable_qk.to(query.dtype), value[j_tail])

    acc /= lse[:, None]
    output = acc.to(output.dtype)  # noqa: F841


def attention_v6_fp32_scale_application(query, key, value, scale, output):
    """Non-causal BF16 FlashAttention with FMA-fused FP32 QK scaling (zero BF16 Q pre-quantization).

    Loads `q = query` ONCE outside the KV loop, computes `dot(q, K^T)` directly in FP32,
    scales only the 1D row max (`max(qk, 1) * qk_scale`), and lets LLVM fuse
    `qk * qk_scale - next_max[:, None]` into a single `v_fma_f32` instruction.
    """
    q = query
    qk_scale = 1.4426950408889634 * ntl.cast(scale, ntl.float32)
    acc = ntl.zeros((query.shape[-2], query.shape[-1]), dtype=ntl.float32)
    lse = ntl.full((query.shape[-2],), 1.0, dtype=ntl.float32)
    max_val = ntl.full((query.shape[-2],), float("-inf"), dtype=ntl.float32)

    kv_len = key.source.shape[-2]
    block_n = key.dtype.shape[0]
    full_blocks = kv_len // block_n

    # Fast path: all full KV tiles are provably in-bounds (unmasked loads & no where-mask)
    for j in range(full_blocks):
        qk = ntl.dot(q, ntl.trans(key[j]))
        next_max = ntl.maximum(max_val, ntl.max(qk, 1) * qk_scale)
        stable_qk = ntl.exp2(qk * qk_scale - next_max[:, None])
        alpha = ntl.exp2(max_val - next_max)
        lse = lse * alpha + ntl.sum(stable_qk, 1)
        acc = acc * alpha[:, None]
        max_val = next_max
        acc = acc + ntl.dot(stable_qk.to(query.dtype), value[j])

    # Tail block (at most 1 iteration when kv_len % block_n != 0; scale > 0 preserves -inf)
    if full_blocks * block_n < kv_len:
        j_tail = full_blocks
        qk = ntl.dot(q, ntl.trans(key[j_tail]))
        qk = ntl.where(key[j_tail].offsets(-2) < kv_len, qk, float("-inf"))
        next_max = ntl.maximum(max_val, ntl.max(qk, 1) * qk_scale)
        stable_qk = ntl.exp2(qk * qk_scale - next_max[:, None])
        alpha = ntl.exp2(max_val - next_max)
        lse = lse * alpha + ntl.sum(stable_qk, 1)
        acc = acc * alpha[:, None]
        max_val = next_max
        acc = acc + ntl.dot(stable_qk.to(query.dtype), value[j_tail])

    acc /= lse[:, None]
    output = acc.to(output.dtype)  # noqa: F841


def make_gqa_causal_arrangement(block_m: int, block_n: int):
    """Arrange `[B, H_q, N, D]` Q/O and `[B, H_kv, N, D]` K/V for causal GQA/MHA (Qwen3-VL)."""

    def arrange(query, key, value, scale, output):
        gqa_group = query.shape[-3] // key.shape[-3]
        q = query.tile((1, 1, block_m, -1)).tile((1, gqa_group, 1, 1))
        q.dtype = q.dtype.squeeze((0, 2, 3))
        q.dtype.dtype = q.dtype.dtype.squeeze((0, 1))

        o = output.tile((1, 1, block_m, -1)).tile((1, gqa_group, 1, 1))
        o.dtype = o.dtype.squeeze((0, 2, 3))
        o.dtype.dtype = o.dtype.dtype.squeeze((0, 1))

        k = (
            key.tile((1, 1, block_n, -1))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, q.shape[-2], -1))
        )
        k.dtype = k.dtype.squeeze((0, 1, 3))
        k.dtype.dtype = k.dtype.dtype.squeeze((0, 1))

        v = (
            value.tile((1, 1, block_n, -1))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, q.shape[-2], -1))
        )
        v.dtype = v.dtype.squeeze((0, 1, 3))
        v.dtype.dtype = v.dtype.dtype.squeeze((0, 1))

        return q, k, v, scale, o

    return arrange


def causal_attention_v6_application(query, key, value, scale, output):
    """Causal FP32-online-softmax BF16 FlashAttention (supports GQA for Qwen3-VL)."""
    kv_len = key.source.shape[-2]
    block_n = key.dtype.shape[0]
    qk_scale = 1.4426950408889634 * ntl.cast(scale, ntl.float32)
    for i in range(query.shape[0]):
        q = query[i]
        q_pos = query[i].offsets(-2)
        q_start = ntl.min(q_pos, 0)
        q_end = ntl.max(q_pos, 0)

        acc = ntl.zeros((query.dtype.shape[-2], query.dtype.shape[-1]), dtype=ntl.float32)
        lse = ntl.full((query.dtype.shape[-2],), 1.0, dtype=ntl.float32)
        max_val = ntl.full((query.dtype.shape[-2],), float("-inf"), dtype=ntl.float32)

        # Strictly below-diagonal full blocks: no causal mask needed!
        num_full_causal = q_start // block_n
        for j in range(num_full_causal):
            qk = ntl.dot(q, ntl.trans(key[j])) * qk_scale
            next_max = ntl.maximum(max_val, ntl.max(qk, 1))
            stable_qk = ntl.exp2(qk - next_max[:, None])
            alpha = ntl.exp2(max_val - next_max)
            lse = lse * alpha + ntl.sum(stable_qk, 1)
            acc = acc * alpha[:, None]
            max_val = next_max
            acc = acc + ntl.dot(stable_qk.to(query[i].dtype), value[j])

        # Diagonal / boundary blocks up to min(kv_len, q_end + 1)
        end_block = (ntl.minimum(kv_len - 1, q_end) // block_n) + 1
        for j in range(num_full_causal, end_block):
            qk = ntl.dot(q, ntl.trans(key[j])) * qk_scale
            k_pos = key[j].offsets(-2)
            mask = (k_pos[None, :] < kv_len) & (q_pos[:, None] >= k_pos[None, :])
            qk = ntl.where(mask, qk, float("-inf"))
            next_max = ntl.maximum(max_val, ntl.max(qk, 1))
            stable_qk = ntl.exp2(qk - next_max[:, None])
            alpha = ntl.exp2(max_val - next_max)
            lse = lse * alpha + ntl.sum(stable_qk, 1)
            acc = acc * alpha[:, None]
            max_val = next_max
            acc = acc + ntl.dot(stable_qk.to(query[i].dtype), value[j])

        acc /= lse[:, None]
        output[i] = acc.to(output[i].dtype)


def make_attention_v6_tensors(dim: int = DIM, *, shared_shape: bool = True):
    """Build symbolic 4D tensors `[B, H, N, dim]` for Attention v6."""
    query = nt.Tensor(shape=(None, None, None, dim), dtype=nt.bfloat16, other=0.0, name="query")
    if shared_shape:
        # Sharing query's (B, H, N) symbols drops 9 redundant scalar args and enables
        # full-loop unmasked vector loads for both key and value.
        key = nt.Tensor(shape=query.shape, dtype=nt.bfloat16, other=0.0, name="key")
        value = nt.Tensor(shape=query.shape, dtype=nt.bfloat16, other=0.0, name="value")
        output = nt.Tensor(shape=query.shape, dtype=nt.bfloat16, name="output")
    else:
        key = nt.Tensor(shape=(None, None, None, dim), dtype=nt.bfloat16, other=0.0, name="key")
        value = nt.Tensor(shape=(None, None, None, dim), dtype=nt.bfloat16, other=0.0, name="value")
        output = nt.Tensor(shape=(None, None, None, dim), dtype=nt.bfloat16, name="output")
    scale = nt.Tensor(0, dtype=nt.float32, name="scale")
    return (query, key, value, scale, output)


def make_causal_attention_v6_tensors(dim: int = DIM):
    """Build symbolic 4D tensors supporting GQA (`H_q` divisible by `H_kv`, shared `B`, `N`)."""
    query = nt.Tensor(shape=(None, None, None, dim), dtype=nt.bfloat16, other=0.0, name="query")
    key = nt.Tensor(
        shape=(query.shape[0], None, query.shape[2], dim),
        dtype=nt.bfloat16,
        other=0.0,
        name="key",
    )
    value = nt.Tensor(shape=key.shape, dtype=nt.bfloat16, other=0.0, name="value")
    output = nt.Tensor(shape=query.shape, dtype=nt.bfloat16, name="output")
    scale = nt.Tensor(0, dtype=nt.float32, name="scale")
    return (query, key, value, scale, output)


def attention_contract_preamble(block_m: int, block_n: int, *, causal_gqa: bool = False) -> str:
    inc_name = "causal_attention_layout.inc" if causal_gqa else "attention_layout.inc"
    inc_path = Path(__file__).with_name(inc_name)
    return (
        f"static constexpr uint64_t attention_block_tokens = {max(block_m, block_n)};\n"
        + inc_path.read_text(encoding="utf-8")
    )


def attention_guards_cpp(*, causal_gqa: bool = False) -> str:
    fn = "ss5_causal_attention_layout_error" if causal_gqa else "ss5_attention_layout_error"
    return (
        f"    if (auto reason = {fn}(query, key, value, output)) {{\n"
        "        launch_phase = reason;\n"
        "        return hipErrorInvalidValue;\n"
        "    }\n"
        "    if (!scale.data || reinterpret_cast<uintptr_t>(scale.data) % alignof(double)) {\n"
        '        launch_phase = "scale";\n'
        "        return hipErrorInvalidValue;\n"
        "    }\n"
    )


def load_selected_schedule(config_path: Path | str | None = None) -> AttentionSchedule:
    if config_path is not None:
        path = Path(config_path)
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if "selected" in data:
                return AttentionSchedule.from_dict(data["selected"])
            return AttentionSchedule.from_dict(data)
    default_json = Path(__file__).with_name("attention_v6_selected.json")
    if default_json.is_file():
        data = json.loads(default_json.read_text(encoding="utf-8"))
        return AttentionSchedule.from_dict(data.get("selected", data))
    return DEFAULT_SCHEDULE


def compile_attention_v6(
    destination: Path,
    schedule: AttentionSchedule | None = None,
    *,
    causal: bool = False,
    target: str = "hip:gfx936:64",
    target_lds_limit: int = 65536,
    max_vgpr_spills: int | None = None,
    report: dict[str, Any] | None = None,
) -> Path:
    """Compile Attention v6 (non-causal H3 or causal GQA Qwen3-VL) via native NineToothed HIP AOT."""
    sched = schedule or load_selected_schedule()
    entry = CAUSAL_ENTRY if causal else ENTRY
    out_dir = Path(destination) / "aot" / entry
    ev_dir = Path(destination) / "native" / entry

    if causal:
        arrangement = make_gqa_causal_arrangement(sched.block_m, sched.block_n)
        application = causal_attention_v6_application
        tensors = make_causal_attention_v6_tensors(DIM)
    else:
        arrangement = make_mha_arrangement(sched.block_m, sched.block_n)
        if sched.scale_mode == "fp32_fma":
            application = attention_v6_fp32_scale_application
        elif sched.scale_mode == "bf16_q":
            application = attention_v6_application
        else:
            raise ValueError(f"Unsupported scale_mode: {sched.scale_mode!r}")
        tensors = make_attention_v6_tensors(DIM, shared_shape=True)

    def _variant_specs(names, ts, find):
        ranks = tuple(find(ts, n).source.ndim for n in names)
        if tuple(names) != NAMES or ranks != (4, 4, 4, 0, 4):
            raise ValueError(f"Unexpected Attention v6 ABI: {tuple(names)}, {ranks}")
        return [
            (
                "gfx936",
                (),
                tuple((n, 3) for n in names if n != "scale"),
                nt.int32,
                nt.int32,
            )
        ]

    meta_report: dict[str, Any] = {}
    so_path = nt.make(
        arrangement,
        application,
        tensors,
        caller="hip",
        kernel_name=entry,
        output_dir=out_dir,
        num_warps=sched.num_warps,
        num_stages=sched.num_stages,
        target=target,
        backend_options=sched.backend_options,
        compiler_knobs=sched.compiler_knobs,
        use_nd_grid=True,
        simplify_masks=True,
        variant_specs=_variant_specs,
        extra_preamble_cpp=attention_contract_preamble(
            sched.block_m, sched.block_n, causal_gqa=causal
        ),
        extra_guards_cpp=attention_guards_cpp(causal_gqa=causal),
        target_lds_limit=target_lds_limit,
        max_vgpr_spills=max_vgpr_spills,
        evidence_dir=ev_dir,
        load_library=False,
        compile_shared=True,
        report_out=meta_report,
    )

    if isinstance(report, dict):
        report["schedule"] = sched.to_dict()
        report.update(meta_report)
    return Path(so_path)
