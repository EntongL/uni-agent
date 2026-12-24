import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _clip_stack_kernel(
    x_ptr, out_ptr,
    clip_value,
    D,
    d0, d1, d2, d3, d4, d5,
    is_int,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    total = tl.num_programs(0) * BLOCK_SIZE

    # Loop over tiles of the flattened output.
    for start in range(pid * BLOCK_SIZE, total, BLOCK_SIZE):
        o = start + tl.arange(0, BLOCK_SIZE)
        mask = o < total

        # Decompose output flat index into (i, j, k, l, m, n) using
        # output shape [d0, d1, d2, d3, d4, d5] (C-contiguous).
        n = o % d5
        r = o // d5
        m = r % d4
        r = r // d4
        l = r % d3
        r = r // d3
        k = r % d2
        r = r // d2
        j = r % d1
        i = r // d1

        # Input is the output with dim D removed (C-contiguous).  For each
        # input dimension p (output coord index q, skipping q == D), the
        # stride is the product of the output sizes after q.
        s0 = d1 * d2 * d3 * d4 * d5
        s1 = d2 * d3 * d4 * d5
        s2 = d3 * d4 * d5
        s3 = d4 * d5
        s4 = d5
        if D == 0:
            xidx = j * s1 + k * s2 + l * s3 + m * s4 + n
        elif D == 1:
            xidx = i * s0 + k * s2 + l * s3 + m * s4 + n
        elif D == 2:
            xidx = i * s0 + j * s1 + l * s3 + m * s4 + n
        elif D == 3:
            xidx = i * s0 + j * s1 + k * s2 + m * s4 + n
        elif D == 4:
            xidx = i * s0 + j * s1 + k * s2 + l * s3 + n
        else:
            xidx = i * s0 + j * s1 + k * s2 + l * s3 + m * s4

        val = tl.load(x_ptr + xidx, mask=mask)
        if is_int:
            # Avoid float promotion truncating negatives on store: clip in
            # float then round-trip through the integer element type.
            vf = val.to(tl.float32)
            vf = tl.minimum(tl.maximum(vf, -clip_value), clip_value)
            val = vf.to(out_ptr.dtype.element_ty)
        else:
            val = tl.minimum(tl.maximum(val, -clip_value), clip_value)
        tl.store(out_ptr + o, val, mask=mask)


class ModelNew(nn.Module):
    def __init__(self, clip_value, stack_dimension):
        super().__init__()
        self.clip_value = clip_value
        self.stack_dimension = stack_dimension

    def forward(self, x):
        shape = list(x.shape)
        D = self.stack_dimension
        out_shape = shape[:D] + [3] + shape[D:]
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        # Pad input shape to 6 dims for the kernel (d0..d5).
        dims = list(shape) + [1] * (6 - len(shape))

        total = out.numel()
        BLOCK_SIZE = 256
        grid = (triton.cdiv(total, BLOCK_SIZE),)
        _clip_stack_kernel[grid](
            x, out,
            self.clip_value,
            D,
            dims[0], dims[1], dims[2], dims[3], dims[4], dims[5],
            x.is_floating_point(),
            BLOCK_SIZE=BLOCK_SIZE,
        )
        return out
