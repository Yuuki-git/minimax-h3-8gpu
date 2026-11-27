"""NineToothed standalone AdaLN / Gate fusion definitions (upgraded to 2D unmasked (1, 256) tile).

Maintains 100% ABI compatibility with `ss5_s3_adaln` and `ss5_s3_gate` while eliminating
1D flatten `sdiv 5376` and enabling 128-bit coalesced vector loads (`5376 = 21 * 256`).
"""
import ninetoothed as nt
import ninetoothed.language as ntl


def elementwise_arrangement(*tensors):
    # 2D tile (1, 256) on [N, 5376] -> 21 exact chunks/row, 0 sdiv, 0 masks!
    arranged = []
    for tensor in tensors:
        t = tensor.tile((1, 256))
        t.dtype = t.dtype.squeeze(0)
        arranged.append(t)
    return tuple(arranged)


def adaln_application(normalized, scale, shift, output):
    # Fixed LM: add(add(x, mul(x, scale)), shift). BF16 at EVERY boundary.
    product = ntl.cast(ntl.cast(normalized, ntl.float32) * ntl.cast(scale, ntl.float32), ntl.bfloat16)
    partial = ntl.cast(ntl.cast(normalized, ntl.float32) + ntl.cast(product, ntl.float32), ntl.bfloat16)
    output = ntl.cast(ntl.cast(partial, ntl.float32) + ntl.cast(shift, ntl.float32), ntl.bfloat16)  # noqa: F841


def gate_application(residual, branch, gate, output):
    product = ntl.cast(ntl.cast(gate, ntl.float32) * ntl.cast(branch, ntl.float32), ntl.bfloat16)
    output = ntl.cast(ntl.cast(residual, ntl.float32) + ntl.cast(product, ntl.float32), ntl.bfloat16)  # noqa: F841
