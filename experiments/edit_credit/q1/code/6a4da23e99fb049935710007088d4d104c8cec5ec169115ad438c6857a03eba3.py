import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _repeat_interleave_cumsum_kernel(
    X,
    OUT,
    S0, S1, S2, S3,
    R0, R1, R2, R3,
    repeats,
    CUMDIM,
    BLOCK: tl.constexpr,
):
    r0 = tl.program_id(0)
    r1 = tl.program_id(1)
    r2 = tl.program_id(2)
    r3 = tl.program_id(3)

    if CUMDIM == 0:
        # cumsum along dim 0; rows are contiguous
        src_off = (r1 // repeats) * S2 * S3 + r2 * S3 + r3
        ptrs = OUT + (r0 * R1 + r1) * R2 * R3 + r2 * R3 + r3
        offs = tl.arange(0, BLOCK)
        m = offs < R0
        vals = tl.load(X + offs * S1 * S2 * S3 + src_off, mask=m, other=0.0)
        c = tl.cumsum(vals, 0)
        tl.store(ptrs + offs * R1 * R2 * R3, c, mask=m)
    elif CUMDIM == 1:
        # cumsum along dim 1; rows are contiguous
        src_off = r0 * S1 * S2 * S3 + (r1 // repeats) * S2 * S3 + r2 * S3 + r3
        ptrs = OUT + (r0 * R1 + r1) * R2 * R3 + r2 * R3 + r3
        offs = tl.arange(0, BLOCK)
        m = offs < R1
        vals = tl.load(X + offs * S2 * S3 + src_off, mask=m, other=0.0)
        c = tl.cumsum(vals, 0)
        tl.store(ptrs + offs * R2 * R3, c, mask=m)
    elif CUMDIM == 2:
        # cumsum along dim 2; rows are contiguous
        src_off = r0 * S1 * S2 * S3 + r1 * S2 * S3 + (r2 // repeats) * S3 + r3
        ptrs = OUT + (r0 * R1 + r1) * R2 * R3 + r2 * R3 + r3
        offs = tl.arange(0, BLOCK)
        m = offs < R2
        vals = tl.load(X + offs * S3 + src_off, mask=m, other=0.0)
        c = tl.cumsum(vals, 0)
        tl.store(ptrs + offs * R3, c, mask=m)
    else:
        # cumsum along dim 3; rows are contiguous
        src_off = r0 * S1 * S2 * S3 + r1 * S2 * S3 + r2 * S3 + (r3 // repeats)
        ptrs = OUT + (r0 * R1 + r1) * R2 * R3 + r2 * R3 + r3
        offs = tl.arange(0, BLOCK)
        m = offs < R3
        vals = tl.load(X + offs + src_off, mask=m, other=0.0)
        c = tl.cumsum(vals, 0)
        tl.store(ptrs + offs, c, mask=m)


class ModelNew(nn.Module):
    def __init__(self, repeats, cumulative_dims, cumul_exclusive, input_shape):
        super().__init__()
        self.repeats = repeats
        self.cumulative_dims = cumulative_dims
        self.cumul_exclusive = cumul_exclusive
        self.input_shape = input_shape

    def forward(self, x):
        src_shape = list(x.shape)
        out_shape = list(src_shape)
        out_shape[self.cumulative_dims] = src_shape[self.cumulative_dims] * self.repeats

        x = x.contiguous()
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)

        S0, S1, S2, S3 = (list(src_shape) + [1, 1, 1, 1])[:4]
        R0, R1, R2, R3 = (list(out_shape) + [1, 1, 1, 1])[:4]

        BLOCK = max(1, triton.next_power_of_2(max(R0, R1, R2, R3)))
        grid = (R0, R1, R2, R3)

        _repeat_interleave_cumsum_kernel[grid](
            x, out,
            S0, S1, S2, S3,
            R0, R1, R2, R3,
            self.repeats,
            self.cumul_exclusive,
            BLOCK=BLOCK,
        )
        return out
